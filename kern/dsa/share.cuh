// share.cuh - the prompt attention in 8 bits (Layer::att8; included by dsa.cu): neighbouring rows select mostly the same
// positions, so kTile of them take their keys and values from rings in shared memory, where each is loaded once for
// all. Every row still has its own list and its own chunks of 32 keys: its result has the bits it has alone.
//
// A row's attention runs on the cached e4m3 codes of K and V as they are stored (the tensor cores' operands: no decode),
// with the queries and the softmax weights rounded to e4m3 as well. The limit is the L2's bandwidth: 1.08 MB for a row
// alone, a quarter to a half of it in a tile.
#pragma once

constexpr int kTile = 4;                    // rows
constexpr int kBlock = 16;                  // keys that are loaded together
constexpr int kStages = 10;                 // blocks in the ring
constexpr int kRing = kStages * kBlock;
constexpr int kLimit = kStages - 2;         // blocks a chunk may lie apart, first to last: one block is always on its way

// The stream of a tile: the positions its rows selected, in ascending order, each once. A row takes its keys in chunks of
// 32, and all keys of a chunk have to be in the ring together. Where a row selected few of the others' positions its chunk
// spreads over more of the stream than that: such a chunk ("wide") gets its 32 keys once more, together, where its last
// one would be.
struct Chunk {              // a row's chunk as the attention needs it
    uint8_t slot[kChunk];   // where its keys lie in the ring
    uint16_t last, next;    // blocks of the stream: its last one, the first one that the chunks after it need
    uint32_t pad[7];
};
static_assert(sizeof(Chunk) == 64);
constexpr int kChunks = kTopK / kChunk;
struct Stream {             // [tile], in the memory of the candidates (dead once the selections are made)
    int32_t pos[kTile * kTopK];
    Chunk chunk[kTile][kChunks];
    int blocks, rows;       // of the stream; rows that attend
    int begin[kTile];       // the first block that a row needs
};
static_assert(sizeof(Stream) <= (size_t)kTile * 2 * kCandCap * 4);
__device__ __forceinline__ Stream* stream_of(uint32_t* cand, int tile) {
    return reinterpret_cast<Stream*>(cand + (size_t)tile * kTile * 2 * kCandCap);
}

// ---- the streams: one CTA per tile. Thread i has entries i and i + 1024 of each row's list, a warp two chunks per row.
constexpr int kListThreads = 1024;
constexpr int kWindow = 1 << 18;            // positions that are in work at once
struct ListSmem {
    uint32_t bits[kWindow / 32];            // positions of the stream
    uint32_t at[kWindow / 32];              // place of a word's first position in it (before: the wide chunks that end there)
    uint32_t wsum[32];
    int first[kTile][kChunks + 2];          // first place of a chunk
    uint8_t wide[kTile][kChunks + 1];
    int again;
};

__global__ void __launch_bounds__(kListThreads, 1) stream_kernel(const Row* rows, int nrows, const int32_t* sel, uint32_t* cand) {
    extern __shared__ __align__(16) uint8_t smraw[];
    ListSmem& S = *reinterpret_cast<ListSmem*>(smraw);
    constexpr int kE = 2 * kTile;           // entries of a thread: row e / 2, its chunk warp + 32 (e % 2)
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r0 = blockIdx.x * kTile;
    pdl_trigger();
    pdl_wait();
    int v[kE], p[kE] = {}, len[kTile], n = 0, live = 0;
#pragma unroll
    for (int q = 0; q < kTile; ++q) {
        const int ps = r0 + q < nrows ? rows[r0 + q].pos : -1;
        len[q] = min(ps + 1, kTopK), n = max(n, ps + 1), live += ps >= 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int i = tid + h * kListThreads;
            v[2 * q + h] = i >= len[q] ? -1 : ps < kTopK ? i : __ldcg(sel + (size_t)(r0 + q) * kTopK + i);
        }
    }
    Stream* const st = stream_of(cand, blockIdx.x);
    if (live == 0) {
        if (tid == 0) st->blocks = 0, st->rows = 0;
        return;
    }
    uint32_t wide = 0;   // bit e
    int total, la[kE], need[kE];
    for (int pass = 0;; ++pass) {
        total = 0;
        for (int w0 = 0; w0 < n; w0 += kWindow) {
            const int nw = (min(n - w0, kWindow) + 31) >> 5, per = (nw + kListThreads - 1) / kListThreads;
            for (int i = tid; i < nw; i += kListThreads) S.bits[i] = 0, S.at[i] = 0;
            __syncthreads();
            int turn[kE];
#pragma unroll
            for (int e = 0; e < kE; ++e) {
                const uint32_t x = (uint32_t)(v[e] - w0);
                turn[e] = 0;
                if (v[e] < 0 || x >= (uint32_t)kWindow) continue;
                if (!(wide >> e & 1)) atomicOr(&S.bits[x >> 5], 1u << (x & 31));
                else if (lane == kChunk - 1) turn[e] = (int)atomicAdd(&S.at[x >> 5], 1u);   // a row has at most one such chunk per word
            }
            __syncthreads();
            const int a = min(tid * per, nw), b = min(a + per, nw);
            uint32_t c = 0, tot;
            for (int i = a; i < b; ++i) c += __popc(S.bits[i]) + kChunk * S.at[i];
            uint32_t o = (uint32_t)total + block_scan<kListThreads>(c, S.wsum, tot);
            for (int i = a; i < b; ++i) {
                const uint32_t x = __popc(S.bits[i]) + kChunk * S.at[i];
                S.at[i] = o, o += x;
            }
            __syncthreads();
#pragma unroll
            for (int e = 0; e < kE; ++e) {
                const bool wd = wide >> e & 1;
                const int l = wd ? __shfl_sync(kFull, v[e], kChunk - 1) : v[e];   // a wide chunk is full
                const uint32_t x = (uint32_t)(l - w0);
                if (l < 0 || x >= (uint32_t)kWindow) continue;
                const uint32_t bw = S.bits[x >> 5], at = S.at[x >> 5];
                p[e] = wd ? (int)(at + __popc(bw)) + kChunk * __shfl_sync(kFull, turn[e], kChunk - 1) + lane
                          : (int)(at + __popc(bw & ((1u << (x & 31)) - 1u)));
            }
            total += (int)tot;
            __syncthreads();
        }
        // Does every chunk fit into the ring, together with the keys of the next one that lie before its end?
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            const int q = e >> 1, c = w + 32 * (e & 1);
            const int m = min(len[q] - c * kChunk, kChunk);   // its keys: their places ascend
            const int lo = __shfl_sync(kFull, p[e], 0), hi = __shfl_sync(kFull, p[e], (m - 1) & 31);
            need[e] = m > 0 ? lo : 0x7FFFFFFF, la[e] = m > 0 ? hi : -1;
            if (lane == 0) S.first[q][c] = need[e], S.wide[q][c] = 0;
        }
        if (tid < kTile) S.first[tid][kChunks] = S.first[tid][kChunks + 1] = 0x7FFFFFFF, S.wide[tid][kChunks] = 0;
        if (tid == 0) S.again = 0;
        __syncthreads();
        uint32_t bad = 0;
#pragma unroll
        for (int e = 0; e < kE; ++e) {
            const int q = e >> 1, c = w + 32 * (e & 1);
            const int from = min(need[e], S.first[q][c + 1]);
            if (la[e] < 0 || la[e] / kBlock - from / kBlock <= kLimit) continue;
            bad = 1;
            if (lane == 0) S.wide[q][(wide >> e & 1) ? c + 1 : c] = 1;
        }
        if (bad && lane == 0) S.again = 1;
        __syncthreads();
        const int again = S.again;
        if (again) {
#pragma unroll
            for (int e = 0; e < kE; ++e) {
                const int q = e >> 1, c = w + 32 * (e & 1);
                if ((S.wide[q][c] || pass == 6) && (c + 1) * kChunk <= len[q]) wide |= 1u << e;   // all of them wide always fits
            }
        }
        __syncthreads();
        if (!again) break;
    }
    const int blocks = (total + kBlock - 1) / kBlock;
#pragma unroll
    for (int e = 0; e < kE; ++e) {
        const int q = e >> 1, c = w + 32 * (e & 1);
        if (c * kChunk >= len[q]) continue;
        if (v[e] >= 0) st->pos[p[e]] = v[e];   // the rows that share a position all write it
        Chunk& k = st->chunk[q][c];
        k.slot[lane] = (uint8_t)((v[e] >= 0 ? p[e] : need[e]) % kRing);
        if (lane == 0) k.last = (uint16_t)(la[e] / kBlock), k.next = (uint16_t)(min(S.first[q][c + 1], S.first[q][c + 2]) / kBlock);
    }
    if (tid < blocks * kBlock - total) st->pos[total + tid] = 0;
    if (tid == 0) st->blocks = blocks, st->rows = live;
    if (tid < kTile) st->begin[tid] = min(S.first[tid][0], S.first[tid][1]) / kBlock;
}

// ---- the attention: one CTA per tile. A row has two warps: one computes the softmax weights P of its next chunk from Q
// and K, the other adds up P V of the chunk before, so that the waits of the one are the other's time at the tensor cores.
// Keys and values have a ring each: a row is through with a key long before it needs the value. Two more warps load each
// ring (one alone waits too long for its own copies). A block has a barrier for its keys (full) and one for the rows that
// are through with it (empty).
constexpr int kLoaders = 2;                 // warps that load a ring, a block each in turn
constexpr int kShareWarps = 2 * kTile + 2 * kLoaders;
struct Weights {                            // of a row's chunk, from its first warp to its second
    uint32_t p[2][4][32];                   // A fragments per half of the dims, [lane]
    float al[2][8], ur[2];                  // what the sums so far have to be multiplied by, by head and by half
    int rescale, last, next;                // Chunk::last, next
    uint8_t slot[kChunk];
};
constexpr int kSlot = kDim + 16;            // 17 x 16 bytes: the same piece of 8 slots in a row lies in 8 different banks
struct ShareSmem {
    uint8_t key[2][kRing][kSlot];           // K and the scales, V
    int32_t pos[2][kStages][kBlock];        // positions of the block that comes into a stage next
    Chunk chunk[kTile][2];                  // chunk c of each row in [c & 1]
    Weights wt[kTile][2];                   // the same
    float sum[kTile][kHeads], unit[kTile][2];   // of all P; the V unit per half of the dims
    uint64_t full[2][kStages], empty[2][kStages], ready[kTile][2], used[kTile][2];
};

__device__ __forceinline__ void mbar_init_n(uint64_t* bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// The thread arrives when its copies so far are through.
__device__ __forceinline__ void arrive_when_copied(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

struct Turn {   // of a ring: the stage of the next block and the parity of its barrier
    int at = 0, parity = 0;
    __device__ __forceinline__ void next(int n) {
        if (++at == n) at = 0, parity ^= 1;
    }
};

// Ring v: 0 = K with the scales, 1 = V.
template <int v>
__device__ __forceinline__ void load_ring(ShareSmem& S, const uint8_t* kvb, const int32_t* pos, int blocks, int turn) {
    const int lane = threadIdx.x & 31, half = lane >> 4, c16 = lane & 15;
    Turn tn;
    for (int b = 0; b < blocks; ++b) {
        if (b % kLoaders == turn && b < kStages) {
            if (lane < kBlock) S.pos[v][tn.at][lane] = pos[b * kBlock + lane];
            __syncwarp();
        } else if (b % kLoaders == turn) {
            mbar_wait(&S.empty[v][tn.at], (uint32_t)(tn.parity ^ 1));
        }
        if (b % kLoaders != turn) {
            tn.next(kStages);
            continue;
        }
#pragma unroll
        for (int i = half; i < kBlock; i += 2) {
            const uint8_t* const from = kvb + (size_t)S.pos[v][tn.at][i] * kKvRow8;
            uint8_t* const to = S.key[v][tn.at * kBlock + i];
            cp_async16(to + 16 * c16, from + v * kDim + 16 * c16, true);
            if (v == 0 && c16 == 0) cp_async16(to + kDim, from + 2 * kDim, true);
        }
        __syncwarp();   // the positions are read
        if (lane < kBlock / 4 && b + kStages < blocks) cp_async16(&S.pos[v][tn.at][4 * lane], pos + (b + kStages) * kBlock + 4 * lane, true);
        arrive_when_copied(&S.full[v][tn.at]);
        tn.next(kStages);
    }
}

// A row's place in ring v: the blocks before `in` are there, it is through with those before `out`.
template <int v>
struct Place {
    ShareSmem& S;
    Turn ti, to;
    int in = 0, out = 0;
    __device__ __forceinline__ explicit Place(ShareSmem& s) : S(s) {}
    __device__ __forceinline__ void need(int upto) {
        for (; in < upto; ++in) mbar_wait(&S.full[v][ti.at], (uint32_t)ti.parity), ti.next(kStages);
    }
    __device__ __forceinline__ void leave(int upto) {
        for (; out < upto; ++out) {
            need(out + 1);   // before that the stage may still hold an older block
            __syncwarp();
            if ((threadIdx.x & 31) == 0) mbar_arrive(&S.empty[v][to.at]);
            to.next(kStages);
        }
    }
};

// Per chunk: S = Q K^T (each half of the 256 dims its own sum: a key has a scale per half), p = 2^(S - M) with M the
// row's running maximum per head, O += P V with the V scale folded into P per half of the dims (in units of the largest
// V scale so far). M and the units change rarely after the first chunks: only then O and l are rescaled.
// Column k of P (a key of the chunk): k = 4 t + 2 b + e + 16 u is key 16 u + 8 b + 4 (t & 1) + 2 e + (b ^ (t >> 1)). So the
// lane whose S entries are keys k .. holds the same keys as A entries of P: no exchange between threads.
__device__ __forceinline__ int key_of(int t, int b, int e) { return 8 * b + 4 * (t & 1) + 2 * e + (b ^ (t >> 1)); }

__device__ __forceinline__ void weigh_row(ShareSmem& S, const AttArgs& a, int q, int r, int len, int begin, int blocks, const uint8_t* kvb, const Chunk* plan) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nc = (len + kChunk - 1) / kChunk;
    auto load_plan = [&](int c) {
        if (lane < 3) cp_async16(reinterpret_cast<uint8_t*>(&S.chunk[q][c & 1]) + 16 * lane, reinterpret_cast<const uint8_t*>(plan + c) + 16 * lane, true);
        cp_async_commit();
    };
    load_plan(0);
    // Queries: k-step s covers dims 32 s .. 32 s + 31, rows = heads g, g + 8; one power-of-two scale per head.
    uint32_t qf[8][4];
    float fq[2];   // S / (code sums x key scale): the query scale, 1/16 and log2(e)
    {
        const size_t qb = (size_t)r * a.ld_q;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float v[8][8], am = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s)
#pragma unroll
                for (int e = 0; e < 4; ++e) {   // dims 32 s + 4 t .. + 3 and 32 s + 16 + 4 t .. + 3
                    const size_t i = qb + (size_t)(g + 8 * hh) * kDim + 32 * s + 16 * (e >> 1) + 4 * t + 2 * (e & 1);
                    float2 w;
                    if (a.in == Fmt::f32) {
                        w = *reinterpret_cast<const float2*>(static_cast<const float*>(a.q) + i);
                    } else {
                        const uint32_t u = *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(a.q) + i);
                        w = make_float2(bf16_val((uint16_t)(u & 0xFFFFu)), bf16_val((uint16_t)(u >> 16)));
                    }
                    v[s][2 * e] = w.x, v[s][2 * e + 1] = w.y;
                    am = fmaxf(am, fmaxf(fabsf(w.x), fabsf(w.y)));
                }
            am = fmaxf(am, __shfl_xor_sync(kFull, am, 1));
            am = fmaxf(am, __shfl_xor_sync(kFull, am, 2));
            const float sc = am > 0.0f ? pow2_scale(am) : 1.0f, inv = __frcp_rn(sc);
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                qf[s][hh] = e4m3x4(v[s][0] * inv, v[s][1] * inv, v[s][2] * inv, v[s][3] * inv);
                qf[s][hh + 2] = e4m3x4(v[s][4] * inv, v[s][5] * inv, v[s][6] * inv, v[s][7] * inv);
            }
            fq[hh] = sc * (kAttScale * 1.4426950408889634f);
        }
    }
    // The V scales of position 0 stand for those of the keys that a row's last chunk does not have.
    const float2 none = len % kChunk ? *reinterpret_cast<const float2*>(kvb + 2 * kDim + 8) : make_float2(0.0f, 0.0f);
    const int ks[2] = {key_of((lane & 7) >> 1, 0, lane & 1), key_of((lane & 7) >> 1, 1, lane & 1)};   // S tile b's column lane & 7
    const int kl[2][2] = {{key_of(t, 0, 0), key_of(t, 0, 1)}, {key_of(t, 1, 0), key_of(t, 1, 1)}};    // the lane's keys
    float M[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};   // l: the lane's own keys
    float U[2] = {0.0f, 0.0f}, iu[2] = {0.0f, 0.0f};      // V unit per half of the dims, 256 / unit
    Place<0> ring(S);
    ring.leave(begin);
    for (int c = 0; c < nc; ++c) {
        cp_async_wait<0>();
        __syncwarp();
        const Chunk& ch = S.chunk[q][c & 1];
        if (c + 1 < nc) load_plan(c + 1);
        ring.need(ch.last + 1);
        // S, columns = keys: tile j = b + 2 u.
        float lo[4][4], hi[4][4];
        const uint8_t* kr[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            kr[j] = S.key[0][ch.slot[ks[j & 1] + 16 * (j >> 1)]] + 16 * (lane >> 3);
#pragma unroll
            for (int e = 0; e < 4; ++e) lo[j][e] = 0.0f, hi[j][e] = 0.0f;
        }
#pragma unroll
        for (int s4 = 0; s4 < 4; ++s4) {   // 64 dims, 4 sums side by side
            uint32_t b[4][4];
            float (&d)[4][4] = s4 < 2 ? lo : hi;
#pragma unroll
            for (int j = 0; j < 4; ++j) ldsm_x4(b[j], kr[j] + 64 * s4);
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma_e4m3(d[j], qf[2 * s4 + h][0], qf[2 * s4 + h][1], qf[2 * s4 + h][2], qf[2 * s4 + h][3], b[j][2 * h], b[j][2 * h + 1]);
        }
        float s[2][8], vs[2][8], mx[2], uc[2];   // [head][key], [half][key]
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int key = kl[j & 1][e] + 16 * (j >> 1), k = 2 * j + e;
                const float4 f = *reinterpret_cast<const float4*>(S.key[0][ch.slot[key]] + kDim);
                const bool there = c * kChunk + key < len;
                const float off = there ? 0.0f : -INFINITY;
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                    s[hh][k] = fmaf(fmaf(hi[j][2 * hh + e], f.y, lo[j][2 * hh + e] * f.x), fq[hh], off);
                vs[0][k] = there ? f.z : none.x, vs[1][k] = there ? f.w : none.y;
            }
        const int last = ch.last, next = c + 1 < nc ? ch.next : blocks;
        __syncwarp();
        ring.leave(min(next, last + 1));
        Weights& W = S.wt[q][c & 1];
        if (c >= 2) mbar_wait(&S.used[q][c & 1], (uint32_t)((c - 2) >> 1 & 1));
        W.slot[lane] = ch.slot[lane];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            mx[hh] = s[hh][0], uc[hh] = vs[hh][0];
#pragma unroll
            for (int k = 1; k < 8; ++k) mx[hh] = fmaxf(mx[hh], s[hh][k]), uc[hh] = fmaxf(uc[hh], vs[hh][k]);
        }
        const bool rescale = __any_sync(kFull, mx[0] > M[0] || mx[1] > M[1] || uc[0] > U[0] || uc[1] > U[1]);
        if (rescale) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(kFull, mx[hh], 1));
                mx[hh] = fmaxf(mx[hh], __shfl_xor_sync(kFull, mx[hh], 2));
                uc[hh] = warp_max(uc[hh]);
                const float mn = fmaxf(M[hh], mx[hh]), un = fmaxf(U[hh], uc[hh]), al = ex2_ftz(M[hh] - mn);
                iu[hh] = 256.0f * __frcp_rn(un);
                if (t == 0) W.al[hh][g] = al;
                if (lane == 0) W.ur[hh] = U[hh] * __frcp_rn(un);
                M[hh] = mn, U[hh] = un;
                l[hh] *= al;
            }
        }
        if (lane == 0) W.rescale = rescale, W.last = last, W.next = next;
#pragma unroll
        for (int k = 0; k < 8; ++k) vs[0][k] *= iu[0], vs[1][k] *= iu[1];
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float p[8], sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) p[k] = ex2_ftz(s[hh][k] - M[hh]), sum += p[k];
            l[hh] += sum;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                W.p[hf][hh][lane] = e4m3x4(p[0] * vs[hf][0], p[1] * vs[hf][1], p[2] * vs[hf][2], p[3] * vs[hf][3]);
                W.p[hf][hh + 2][lane] = e4m3x4(p[4] * vs[hf][4], p[5] * vs[hf][5], p[6] * vs[hf][6], p[7] * vs[hf][7]);
            }
        }
        if (c + 1 == nc) {
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                l[hh] += __shfl_xor_sync(kFull, l[hh], 1);
                l[hh] += __shfl_xor_sync(kFull, l[hh], 2);
                if (t == 0) S.sum[q][g + 8 * hh] = l[hh];
                if (lane == 0) S.unit[q][hh] = U[hh];
            }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&S.ready[q][c & 1]);
        ring.leave(next);   // blocks still to come: they may wait for the row's second warp, so not before its turn
    }
}

__device__ __forceinline__ void add_row(ShareSmem& S, const AttArgs& a, int q, int r, int len, int begin) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, nc = (len + kChunk - 1) / kChunk;
    const int kp = key_of((lane >> 2) & 3, (lane >> 1) & 1, lane & 1) + (lane & 16);   // V load's row lane
    float O[2 * 16][4];   // [8 dims][row g: col 2 t, 2 t + 1; row g + 8]
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) O[j][e] = 0.0f;
    Place<1> ring(S);
    ring.leave(begin);
    for (int c = 0; c < nc; ++c) {
        mbar_wait(&S.ready[q][c & 1], (uint32_t)(c >> 1 & 1));
        const Weights& W = S.wt[q][c & 1];
        if (W.rescale) {
            const float al[2] = {W.al[0][g], W.al[1][g]}, ur[2] = {W.ur[0], W.ur[1]};
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float f0 = al[0] * ur[j >> 4], f1 = al[1] * ur[j >> 4];
                O[j][0] *= f0, O[j][1] *= f0, O[j][2] *= f1, O[j][3] *= f1;
            }
        }
        uint32_t pf[2][4];
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int i = 0; i < 4; ++i) pf[hf][i] = W.p[hf][i][lane];
        const uint8_t* const vr = S.key[1][W.slot[kp]];
        const int next = W.next;
        ring.need(W.last + 1);
#pragma unroll
        for (int d = 0; d < 16; ++d) {   // dims 16 d .. 16 d + 15
            uint32_t v[4];
            ldsm_t8(v, vr + 16 * d);
            const uint32_t (&f)[4] = pf[d >> 3];
            mma_e4m3(O[2 * d], f[0], f[1], f[2], f[3], v[0], v[2]);
            mma_e4m3(O[2 * d + 1], f[0], f[1], f[2], f[3], v[1], v[3]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&S.used[q][c & 1]);
        ring.leave(next);
    }
    // o = O x unit / (256 l), then the outputs attend_kernel writes.
    uint32_t w[4][2][8];   // [64-dim step][head][8 dims]: bf16 pairs
    float am = 0.0f;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const float il = __frcp_rn(S.sum[q][g + 8 * hh]) * (1.0f / 256.0f);
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float f = il * S.unit[q][j >> 4], v0 = O[j][2 * hh] * f, v1 = O[j][2 * hh + 1] * f;
            const int d = (g + 8 * hh) * kDim + 8 * j + 2 * t;
            const uint32_t b = pack_bf16(v0, v1);
            w[j >> 3][hh][j & 7] = b;
            am = fmaxf(am, fmaxf(fabsf(bf16_val((uint16_t)(b & 0xFFFFu))), fabsf(bf16_val((uint16_t)(b >> 16)))));
            if (a.out16) *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + d) = b;
            else if (a.out && !a.q8 && !a.a4) *reinterpret_cast<float2*>(a.out + (size_t)r * a.ld_out + d) = make_float2(v0, v1);
        }
    }
    if (a.a4) {
        const float u = kern::a4p::unit(warp_max(am));
        if (lane == 0) a.a4u[r] = u;
#pragma unroll
        for (int k = 0; k < 4; ++k) store_a4(a, r, k, w[k], u);
    } else if (a.q8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) store_q8(a, r, k, w[k]);
    }
}

__global__ void __launch_bounds__(32 * kShareWarps, 1) share_kernel(const AttArgs a, uint32_t* cand) {
    extern __shared__ __align__(16) uint8_t smraw[];
    ShareSmem& S = *reinterpret_cast<ShareSmem*>(smraw);
    const int tid = threadIdx.x, w = tid >> 5;
    // A scheduler of the SM (warps w mod 4) gets a first warp of one row and a second warp of another.
    const int q = w < kTile ? w : (w + 2) % kTile, r = blockIdx.x * kTile + q;
    pdl_trigger();
    pdl_wait();
    const Stream* const st = stream_of(cand, blockIdx.x);
    const int blocks = st->blocks, live = st->rows;
    if (live == 0) return;
    if (tid < 2 * kStages) mbar_init_n(&S.full[tid & 1][tid >> 1], 32), mbar_init_n(&S.empty[tid & 1][tid >> 1], (uint32_t)live);
    if (tid < 2 * kTile) mbar_init_n(&S.ready[tid >> 1][tid & 1], 1), mbar_init_n(&S.used[tid >> 1][tid & 1], 1);
    // The rows of a launch are one sequence's.
    int base = 0;
#pragma unroll
    for (int i = 0; i < kTile; ++i) {
        const int ri = blockIdx.x * kTile + i;
        if (ri < a.nrows && a.rows[ri].pos >= 0) base = a.rows[ri].base;
    }
    const uint8_t* const kvb = a.kv + (size_t)base * kKvRow8;
    __syncthreads();
    if (tid == 0) mbar_init_fence();
    __syncthreads();
    if (w >= 2 * kTile) {
        const int turn = (w - 2 * kTile) >> 1;
        if (w & 1) load_ring<1>(S, kvb, st->pos, blocks, turn);
        else load_ring<0>(S, kvb, st->pos, blocks, turn);
        cp_async_wait<0>();
        return;
    }
    const int len = r < a.nrows ? min(a.rows[r].pos + 1, kTopK) : 0;
    if (len <= 0) return;
    if (w >= kTile) add_row(S, a, q, r, len, st->begin[q]);
    else weigh_row(S, a, q, r, len, st->begin[q], blocks, kvb, st->chunk[q]);
}
