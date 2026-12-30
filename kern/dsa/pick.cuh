// pick.cuh - the prompt's selection (included by dsa.cu): the exact top 2,048 of every row, without storing scores and with
// one pass over the keys.
//
// pick_kernel<true> scores a sample of the keys (sample.h); bound_kernel takes the kth best of these as the row's bound, k such
// that about 3,000 keys are expected at or above it, and almost surely between 2,048 and kListCap. pick_kernel<false> scores
// every key and lists those (score, position) in the row's candidates. The rows whose list came out too short or too long go
// through these three once more with another sample (round 1). trim_kernel cuts each list to the best 2,048 and writes their
// positions in ascending order. A row that failed twice is done alone by rescue_kernel, which narrows the bound until the list
// fits. So the samples decide the time, never the result: the order (score, then the
// lower position) is total, and the best 2,048 of any list that has all of them are the best 2,048.
#pragma once

struct PickArgs {
    const Row* rows;
    int nrows;
    const uint8_t* ikc;
    const float* iks;
    const uint8_t* iq;
    const float* iw;
    uint32_t* cand;     // [rows][ld]: up to kCandCap (score, position) pairs
    uint32_t* ccount;
    Bound* bound;
    uint32_t* samp;     // [rows][ld] order keys of the sample; the memory of cand, a row's in its own part of it: round 1
    int ld;             // takes samples of some rows while the lists of the others wait for trim_kernel
    int32_t* sel;
    uint32_t* stats;
    int round;          // 1: only the rows whose list of round 0 did not fit
};

constexpr int kListCap = kCandCap - 8;      // keys of a list that is whole (pick_kernel adds up to 8 at once)
__device__ __forceinline__ bool fits(uint32_t c) { return c >= (uint32_t)kTopK && c <= (uint32_t)kListCap; }
__host__ __device__ constexpr int ld_samp_of(int ctx_cap) {
    int m = 0;
    for (int n = 1 << 14; n <= 1 << 18; n <<= 2)   // the longest rows of strides 16 and 32 (stride 8 has fewer keys)
        if (const int k = (n < ctx_cap ? n : ctx_cap) / stride_of(n) + 1; k > m) m = k;
    if (const int k = ctx_cap / stride_of(ctx_cap) + 1; k > m) m = k;
    return (m + 31) & ~31;
}

// ---- the scores of a tile of rows, on FP8 tensor cores: the products and the epilogue of score_kernel's, so its bits. A warp
// has 16 rows for the whole kernel (their queries: the A operands) and takes 32 keys a round from its stream's stages.
constexpr int kPickGroups = 2;                      // groups of 16 rows in a CTA
constexpr int kPickRows = 16 * kPickGroups;
constexpr int kPickStreams = kScoreWarps / kPickGroups;
constexpr int kPieceRounds = 8;
constexpr int kPieceKeys = kPieceRounds * kPickStreams * kRoundKeys;   // keys that a CTA takes in a row
struct PickSmem {
    uint8_t keys[kPickStreams][2][kRoundKeys * kIdxRow];
    uint64_t bar[kPickStreams][2];
    int pos[kPickRows], base[kPickRows], longest[kPickRows];
};

template <bool SAMPLE>
__global__ void __launch_bounds__(kScoreWarps * 32) pick_kernel(const PickArgs a) {
    extern __shared__ __align__(128) uint8_t smraw[];
    PickSmem& S = *reinterpret_cast<PickSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int grp = warp % kPickGroups, st = warp / kPickGroups, r0 = blockIdx.x * kPickRows;
    if (tid < kPickRows) {
        const Row w = r0 + tid < a.nrows ? a.rows[r0 + tid] : Row{0, -1};
        bool live = w.pos >= kTopK && (!SAMPLE || sampled(w.pos));
        if (live && a.round) live = SAMPLE ? !fits(__ldcg(a.ccount + r0 + tid)) : a.bound[r0 + tid].last >= 0;
        S.pos[tid] = live ? w.pos : -1, S.base[tid] = w.base, S.longest[tid] = w.pos;
    }
    __syncthreads();
    int maxp = -1, base = 0, longest = 0;
#pragma unroll
    for (int i = 0; i < kPickRows; ++i) {
        if (S.pos[i] > maxp) maxp = S.pos[i], base = S.base[i];
        longest = max(longest, S.longest[i]);
    }
    // The rows of a tile are of one stride, their longest one's.
    const int stride = SAMPLE ? stride_of(longest + 1) : 1, kend = SAMPLE ? sample_keys(maxp, stride, a.round) : maxp + 1;
    auto at = [&](int k) { return (size_t)(SAMPLE ? sample_at(k, stride, a.round) : k); };   // the position of key k
    if (maxp < 0 || (int)blockIdx.y * kPieceKeys >= kend) return;
    auto first = [&](int i) {   // first key of the stream's round i, or -1
        const int k = ((int)blockIdx.y + i / kPieceRounds * (int)gridDim.y) * kPieceKeys + (i % kPieceRounds * kPickStreams + st) * kRoundKeys;
        return k < kend ? k : -1;
    };
    const uint8_t* const ikc = a.ikc + (size_t)base * kIdxRow;
    const float* const iks = a.iks + base;
    const bool producer = grp == 0 && lane == 0;
    uint64_t* const bar = S.bar[st];
    auto issue = [&](int k, int sg) {
        if (!producer) return;
        const int n = min(kRoundKeys, kend - k);
        if constexpr (SAMPLE) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&bar[sg])), "r"((uint32_t)(n * kIdxRow)) : "memory");
            for (int i = 0; i < n; ++i)
                asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                                 smem_u32(S.keys[st][sg] + i * kIdxRow)),
                             "l"(ikc + at(k + i) * kIdxRow), "r"((uint32_t)kIdxRow), "r"(smem_u32(&bar[sg])) : "memory");
        } else {
            bulk_load(S.keys[st][sg], ikc + (size_t)k * kIdxRow, (uint32_t)(n * kIdxRow), &bar[sg]);
        }
    };
    auto scales = [&](int k, float (&sk)[4][2]) {
#pragma unroll
        for (int tl = 0; tl < 4; ++tl)
#pragma unroll
            for (int e = 0; e < 2; ++e) sk[tl][e] = ldg_nc4(iks + at(min(k + 8 * tl + 2 * t + e, kend - 1)));
    };
    if (producer) {
        mbar_init(&bar[0]), mbar_init(&bar[1]);
        mbar_init_fence();
    }
    asm volatile("bar.sync %0, %1;" ::"r"(1 + st), "r"(32 * kPickGroups) : "memory");   // the stream's other warp waits on them too
    float skc[4][2], skn[4][2];
    int kc = first(0);
    if (kc >= 0) {
        issue(kc, 0), scales(kc, skc);
        if (const int k = first(1); k >= 0) issue(k, 1);
    }
    const int s[2] = {grp * 16 + g, grp * 16 + g + 8}, p[2] = {S.pos[s[0]], S.pos[s[1]]};   // the lane's rows
    uint32_t qa[kIdxHeads][4][4];
    float wv[2][kIdxHeads], under[2];   // the largest float below the bound
    int edge[2];                        // rounds from a later key on need more than the bound
    uint32_t* count[2];
    uint2* list[2];
    Bound bd[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 v = p[e] >= 0 ? *reinterpret_cast<const uint4*>(a.iq + (size_t)(r0 + s[e]) * kIq + h * kIdxDim + 32 * t + 16 * c)
                                          : make_uint4(0, 0, 0, 0);
                qa[h][2 * c][e] = v.x, qa[h][2 * c][e + 2] = v.y, qa[h][2 * c + 1][e] = v.z, qa[h][2 * c + 1][e + 2] = v.w;
            }
            wv[e][h] = p[e] >= 0 ? a.iw[(size_t)(r0 + s[e]) * kIdxHeads + h] : 0.0f;
        }
        bd[e] = !SAMPLE && p[e] >= 0 ? a.bound[r0 + s[e]] : Bound{0, 0};
        under[e] = p[e] < 0 ? INFINITY : bd[e].key == 0 ? -INFINITY : bd[e].key == 0x80000000u ? -1e-45f : key_float(bd[e].key - 1u);
        edge[e] = p[e] < 0 ? 0x7FFFFFFF : min(p[e], bd[e].last) - kRoundKeys;
        count[e] = a.ccount + r0 + s[e];
        list[e] = reinterpret_cast<uint2*>(a.cand + (size_t)(r0 + s[e]) * a.ld);
    }
    for (int i = 0; kc >= 0; ++i) {
        const int sg = i & 1, kn = first(i + 1);
        if (kn >= 0) scales(kn, skn);
        mbar_wait(&bar[sg], (uint32_t)(i >> 1) & 1u);
        float sc[2][8];   // [row][key 8 tl + 2 t + e at 2 tl + e]
#pragma unroll
        for (int tl = 0; tl < 4; tl += 2) {   // two tiles x 4 heads: 8 sums side by side
            float c[2][kIdxHeads][4];
            uint4 k0[2], k1[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint8_t* const kr = S.keys[st][sg] + (8 * (tl + j) + g) * kIdxRow + 32 * t;
                k0[j] = *reinterpret_cast<const uint4*>(kr), k1[j] = *reinterpret_cast<const uint4*>(kr + 16);
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) c[j][h][e] = 0.0f;
            }
#pragma unroll
            for (int x = 0; x < 4; ++x)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int h = 0; h < kIdxHeads; ++h) {
                        const uint4& k = x < 2 ? k0[j] : k1[j];
                        mma_e4m3(c[j][h], qa[h][x][0], qa[h][x][1], qa[h][x][2], qa[h][x][3], x & 1 ? k.z : k.x, x & 1 ? k.w : k.y);
                    }
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float acc = wv[e >> 1][0] * fmaxf(c[j][0][e], 0.0f);
#pragma unroll
                    for (int h = 1; h < kIdxHeads; ++h) acc = fmaf(wv[e >> 1][h], fmaxf(c[j][h][e], 0.0f), acc);
                    sc[e >> 1][2 * (tl + j) + (e & 1)] = acc * skc[tl + j][e & 1];
                }
        }
        asm volatile("bar.sync %0, %1;" ::"r"(1 + st), "r"(32 * kPickGroups) : "memory");
        if (const int k = first(i + 2); k >= 0) issue(k, sg);
        const int k0 = kc + 2 * t;
        if constexpr (SAMPLE) {
#pragma unroll
            for (int e = 0; e < 2; ++e)
                if (p[e] >= 0)
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl)   // keys past the row's end: bound_kernel does not read them
                        if (k0 + 8 * tl < a.ld)
                            *reinterpret_cast<uint2*>(a.samp + (size_t)(r0 + s[e]) * a.ld + k0 + 8 * tl) =
                                make_uint2(order_key(sc[e][2 * tl]), order_key(sc[e][2 * tl + 1]));
        } else {
            // Hit j of a row (bit 7 - j): the sign of what lies below its bound minus the score.
            uint32_t m[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                m[e] = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) m[e] = __funnelshift_l(__float_as_uint(under[e] - sc[e][j]), m[e], 1);
                if (kc > edge[e])   // keys past the row's end, or equal to the bound but behind its last position
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int k = k0 + 8 * (j >> 1) + (j & 1);
                        if (k > p[e] || (k > bd[e].last && order_key(sc[e][j]) == bd[e].key)) m[e] &= ~(0x80u >> j);
                    }
            }
            // The hits of a row (4 lanes) go to its list together: one atomic, 8 rows' counters side by side.
            const uint32_t own = (uint32_t)__popc(m[0]) | (uint32_t)__popc(m[1]) << 16;
            const uint32_t o1 = __shfl_xor_sync(kFull, own, 1), two = own + o1, o2 = __shfl_xor_sync(kFull, two, 2), all = two + o2;
            const uint32_t before = (t & 1 ? o1 : 0u) + (t & 2 ? o2 : 0u);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint32_t n = e ? all >> 16 : all & 0xFFFFu;
                uint32_t at = 0;
                if (t == 0 && n) at = atomicAdd(count[e], n);
                at = __shfl_sync(kFull, at, 0, 4) + (e ? before >> 16 : before & 0xFFFFu);
                if (at > (uint32_t)kListCap) m[e] = 0;   // the list is full: rescue_kernel, the count says so
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (m[e] & 0x80u >> j) list[e][at++] = make_uint2(__float_as_uint(sc[e][j]), (uint32_t)(k0 + 8 * (j >> 1) + (j & 1)));
            }
        }
        kc = kn;
#pragma unroll
        for (int tl = 0; tl < 4; ++tl) skc[tl][0] = skn[tl][0], skc[tl][1] = skn[tl][1];
    }
}

// ---- the bound of a row: the kth best of its sample, or (0, everything) for a row that lists all its keys. The key to 24
// bits (that lists a few keys more); all of it, and of the keys equal to it only those up to a position, where many are equal.
constexpr int kBoundThreads = 256;
__global__ void __launch_bounds__(kBoundThreads) bound_kernel(const PickArgs a) {
    __shared__ uint32_t h[kHistBins], wsum[32], res[4];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, pos = a.rows[r].pos;
    if (pos < kTopK) {
        if (tid == 0) a.ccount[r] = 0;
        return;
    }
    if (a.round && fits(__ldcg(a.ccount + r))) {
        if (tid == 0) a.bound[r].last = -1;   // for pick_kernel<false>: the row is done
        return;
    }
    Bound b{0, 0x7FFFFFFF};
    if (sampled(pos)) {
        if (tid < kPickRows) {
            const int rr = r / kPickRows * kPickRows + tid;
            int m = rr < a.nrows ? a.rows[rr].pos : -1;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(kFull, m, o));
            if (tid == 0) res[0] = (uint32_t)stride_of(m + 1);
        }
        __syncthreads();
        const int stride = (int)res[0], n = sample_keys(pos, stride, a.round);
        uint32_t need = (uint32_t)min(rank_of(stride), n);
        const uint32_t* const x = a.samp + (size_t)r * a.ld;
        // The digit of the need-th best among the samples that `digit` gives a bin.
        auto step = [&](auto digit) {
            for (int i = tid; i < kHistBins; i += kBoundThreads) h[i] = 0;
            __syncthreads();
            for (int i = tid; i < n; i += kBoundThreads)
                if (const int d = digit(i, x[i]); d >= 0) atomicAdd(&h[d], 1u);
            __syncthreads();
            find_bin<kHistBins / kBoundThreads, kBoundThreads>(h, need, wsum, res);
            need -= res[1];
            return res[0];
        };
        const uint32_t d0 = step([&](int, uint32_t v) { return (int)(v >> 20); });
        const uint32_t hi = d0 << 12 | step([&](int, uint32_t v) { return v >> 20 == d0 ? (int)(v >> 8 & 4095u) : -1; });
        const uint32_t equal = res[2];
        b.key = hi << 8;
        __syncthreads();
        if (equal > 8) {
            b.key |= step([&](int, uint32_t v) { return v >> 8 == hi ? (int)(v & 255u) : -1; });
            const uint32_t key = b.key;
            const int sh = max(0, 20 - __clz(n));   // n >> sh < 4096
            const int d = kHistBins - 1 - (int)step([&](int i, uint32_t v) { return v == key ? kHistBins - 1 - (i >> sh) : -1; });
            b.last = ((d + 1) << sh) * stride - 1;
        }
    }
    __syncthreads();   // every thread has read the row's counter
    if (tid == 0) {
        a.bound[r] = b, a.ccount[r] = 0;
        if (a.round && a.stats) atomicAdd(&a.stats[4], 1u);
    }
}

// ---- the cut of a list
constexpr int kTrimThreads = 512;
struct TrimSmem {
    uint32_t h[kHistBins];                          // a histogram, then the positions as bits, a window at a time
    uint32_t wsum[32], res[4];
};
constexpr int kTrimWindow = kHistBins * 32;

// The warp of a thread, for code that only lane 0 runs. CUDA 13.0's compiler sees that tid / 32 leaves no rest there and
// then takes that for granted at every tid / 32 of the kernel: the other lanes got addresses between two words.
__device__ __forceinline__ int warp_of(int tid) {
#ifdef _WIN32
    return tid >> 5;
#else
    int w;
    asm("shr.s32 %0, %1, 5;" : "=r"(w) : "r"(tid));
    return w;
#endif
}

// The best 2,048 of the c listed keys (2,048 <= c <= kListCap) of a row of n keys, their positions ascending into sel. x =
// (order key - the list's smallest) : (n - 1 - position) orders the keys and has few bits: two or three digits decide.
__device__ __forceinline__ void trim_row(TrimSmem& S, const PickArgs& a, int r, int n, int c) {
    const int tid = threadIdx.x;
    constexpr int kPer = kCandCap / kTrimThreads;
    const uint2* const from = reinterpret_cast<const uint2*>(a.cand + (size_t)r * a.ld);
    uint2 v[kPer];
    uint32_t lo = 0xFFFFFFFFu, hi = 0;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int i = tid + e * kTrimThreads;
        v[e] = __ldcg(from + (i < c ? i : 0));   // no branch: all loads are on their way before the first is used
    }
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const bool there = tid + e * kTrimThreads < c;
        const uint32_t k = order_key(__uint_as_float(v[e].x));
        v[e] = make_uint2(k, there ? v[e].y : 0xFFFFFFFFu);
        lo = there ? min(lo, k) : lo, hi = there ? max(hi, k) : hi;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lo = min(lo, __shfl_xor_sync(kFull, lo, o)), hi = max(hi, __shfl_xor_sync(kFull, hi, o));
    if ((tid & 31) == 0) S.h[warp_of(tid)] = lo, S.h[32 + warp_of(tid)] = hi;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < kTrimThreads / 32; ++w) lo = min(lo, S.h[w]), hi = max(hi, S.h[32 + w]);
    __syncthreads();
    const int pb = 32 - __clz(n - 1);
    auto dist = [&](uint2 u) { return (uint64_t)(u.x - lo) << pb | (uint32_t)(n - 1 - (int)u.y); };
    uint64_t cut = 0;       // the smallest x that stays, its bits below `w` still open
    int w = pb + 32 - __clz((int)(hi - lo));
    uint32_t left = (uint32_t)kTopK, in = (uint32_t)c;   // of the `in` keys that agree with the cut so far `left` stay
    while (in > left) {
        const int s = max(0, w - 12);
        for (int i = tid; i < kHistBins; i += kTrimThreads) S.h[i] = 0;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < kPer; ++e)
            if ((int)v[e].y >= 0) {
                const uint64_t x = dist(v[e]);
                if (x >> w == cut >> w) atomicAdd(&S.h[(uint32_t)(x >> s) & 4095u], 1u);
            }
        __syncthreads();
        find_bin<kHistBins / kTrimThreads, kTrimThreads>(S.h, left, S.wsum, S.res);
        cut |= (uint64_t)S.res[0] << s, left -= S.res[1], in = S.res[2], w = s;
        __syncthreads();
    }
    if (tid == 0 && a.stats) {
        atomicAdd(&a.stats[0], 1u), atomicMax(&a.stats[3], (uint32_t)c);
        if (w < pb) atomicAdd(&a.stats[2], 1u);   // equal scores on both sides
    }
    int32_t* const to = a.sel + (size_t)r * kTopK;
    uint32_t done = 0;
    for (int w0 = 0; w0 < n; w0 += kTrimWindow) {
        const int nw = min((n - w0 + 31) >> 5, kHistBins), per = (nw + kTrimThreads - 1) / kTrimThreads, a0 = tid * per;
        for (int i = tid; i < nw; i += kTrimThreads) S.h[i] = 0;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < kPer; ++e)
            if (const uint32_t p = v[e].y - (uint32_t)w0; (int)v[e].y >= 0 && p < (uint32_t)kTrimWindow && dist(v[e]) >= cut)
                atomicOr(&S.h[p >> 5], 1u << (p & 31));
        __syncthreads();
        uint32_t m = 0, tot;
        for (int i = a0; i < min(a0 + per, nw); ++i) m += (uint32_t)__popc(S.h[i]);
        uint32_t o = done + block_scan<kTrimThreads>(m, S.wsum, tot);
        for (int i = a0; i < min(a0 + per, nw); ++i)
            for (uint32_t b = S.h[i]; b; b &= b - 1) to[o++] = w0 + i * 32 + __ffs(b) - 1;
        done += tot;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kTrimThreads, 2) trim_kernel(const PickArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, n = a.rows[r].pos + 1;
    if (n <= kTopK) return;
    const uint32_t c = __ldcg(a.ccount + r);
    if (!fits(c)) return;   // rescue_kernel's
    trim_row(*reinterpret_cast<TrimSmem*>(smraw), a, r, n, (int)c);
}

// ---- the rows whose list did not fit twice, spread over one CTA per SM (none: a read per row). The row's scores come from the decode
// step's arrangement (the keys as A), which has the same bits. Digit by digit it finds a bound that at least 2,048 and at
// most kListCap keys reach, then lists those. Also sets every row's counter back to 0 for the next launch.
template <class F>
__device__ __forceinline__ void score_row(const PickArgs& a, int r, int base, int n, F use) {   // use(position, order key)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    constexpr int kWarps = kTrimThreads / 32;
    uint4 q[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (g < kIdxHeads) {
        const uint4* const qp = reinterpret_cast<const uint4*>(a.iq + (size_t)r * kIq + g * kIdxDim + 32 * t);
        q[0] = qp[0], q[1] = qp[1];
    }
    const float w0 = a.iw[(size_t)r * kIdxHeads + 2 * (t & 1)], w1 = a.iw[(size_t)r * kIdxHeads + 2 * (t & 1) + 1];
    for (int k = 16 * warp; k < n; k += 16 * kWarps) {
        uint4 x[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint4* const kr = reinterpret_cast<const uint4*>(a.ikc + (size_t)(base + min(k + g + 8 * e, n - 1)) * kIdxRow + 32 * t);
            x[e][0] = kr[0], x[e][1] = kr[1];
        }
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_e4m3(c, x[0][0].x, x[1][0].x, x[0][0].y, x[1][0].y, q[0].x, q[0].y);
        mma_e4m3(c, x[0][0].z, x[1][0].z, x[0][0].w, x[1][0].w, q[0].z, q[0].w);
        mma_e4m3(c, x[0][1].x, x[1][1].x, x[0][1].y, x[1][1].y, q[1].x, q[1].y);
        mma_e4m3(c, x[0][1].z, x[1][1].z, x[0][1].w, x[1][1].w, q[1].z, q[1].w);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float y0 = fmaxf(c[2 * e], 0.0f), y1 = fmaxf(c[2 * e + 1], 0.0f), s0 = __shfl_xor_sync(kFull, fmaf(w1, y1, w0 * y0), 1);
            const int p = k + g + 8 * e;
            if (t == 1 && p < n) use(p, order_key(fmaf(w1, y1, fmaf(w0, y0, s0)) * a.iks[(size_t)base + p]));
        }
    }
}

__global__ void __launch_bounds__(kTrimThreads, 1) rescue_kernel(const PickArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    TrimSmem& S = *reinterpret_cast<TrimSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int tid = threadIdx.x;
    for (int b0 = blockIdx.x; b0 < a.nrows; b0 += gridDim.x * kTrimThreads) {
        const int mine = b0 + tid * gridDim.x;
        bool open = false;
        if (mine < a.nrows) {
            const uint32_t c = __ldcg(a.ccount + mine);
            open = a.rows[mine].pos >= kTopK && !fits(c);
            if (c) a.ccount[mine] = 0;
        }
        for (;;) {
            // the lowest open thread's row
            uint32_t tot;
            const uint32_t o = block_scan<kTrimThreads>((uint32_t)open, S.wsum, tot);
            if (tot == 0) break;
            if (open && o == 0) S.res[3] = (uint32_t)mine, open = false;
            __syncthreads();
            const int r = (int)S.res[3], base = a.rows[r].base, n = a.rows[r].pos + 1, pb = 32 - __clz(n - 1);
            uint64_t bound = 0;
            uint32_t left = (uint32_t)kTopK;
            for (int w = 32 + pb;;) {
                const int s = max(0, w - 12);
                for (int i = tid; i < kHistBins; i += kTrimThreads) S.h[i] = 0;
                __syncthreads();
                score_row(a, r, base, n, [&](int p, uint32_t k) {
                    const uint64_t x = (uint64_t)k << pb | (uint32_t)(n - 1 - p);
                    if (x >> w == bound >> w) atomicAdd(&S.h[(uint32_t)(x >> s) & 4095u], 1u);
                });
                __syncthreads();
                find_bin<kHistBins / kTrimThreads, kTrimThreads>(S.h, left, S.wsum, S.res);
                bound |= (uint64_t)S.res[0] << s, w = s;
                const uint32_t listed = kTopK - left + S.res[1] + S.res[2];
                left -= S.res[1];
                __syncthreads();
                if (listed <= (uint32_t)kListCap) break;
            }
            if (tid == 0) S.res[2] = 0;
            __syncthreads();
            uint2* const to = reinterpret_cast<uint2*>(a.cand + (size_t)r * a.ld);
            score_row(a, r, base, n, [&](int p, uint32_t k) {
                if (((uint64_t)k << pb | (uint32_t)(n - 1 - p)) >= bound) to[atomicAdd(&S.res[2], 1u)] = make_uint2(__float_as_uint(key_float(k)), (uint32_t)p);
            });
            __threadfence();
            __syncthreads();
            const int c = (int)S.res[2];
            __syncthreads();
            if (tid == 0 && a.stats) atomicAdd(&a.stats[1], 1u);
            trim_row(S, a, r, n, c);
        }
    }
}
