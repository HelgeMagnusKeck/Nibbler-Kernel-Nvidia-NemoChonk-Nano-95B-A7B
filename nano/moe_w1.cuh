// moe_w1.cuh - part of moe_prompt.cu (included inside its anonymous namespace): the first product of all routed experts of a
// prompt chunk on two-term A4 rows, with the squared ReLU and the requantization of its outputs (h as A4 rows).
//
// A job is a tile: 256 weight rows (16 m16 tiles) x up to 128 columns, the pairs that chose the expert. What such a product
// costs is mostly the way of its factors from the L2 into shared memory, and a tile this wide and high takes the fewest bytes a
// product. One CTA an SM runs for the whole launch, its 4 x 2 warps with 64 rows x 64 columns of a job each: their sums fill
// the SM's registers. The jobs are claimed from a counter, two ahead, so that no SM waits for another one at the end.
//
// The K steps (64 values) of all the jobs run through a ring of kRing slots in shared memory, and no step has a barrier of the
// CTA. A slot has two mbarriers: `full` ends a phase when the copies of all the threads have landed in it, `left` when each warp
// has its last fragments of it in registers. One step after leaving a slot a warp waits for the others to leave it too and
// copies its share of the slot's next step, kRing - 1 steps ahead of its own: of the next job at the end of this one. Every warp
// leaves and fills every slot, also one that has no column in the job, so nobody can wait for ever. A warp that is done with a
// job's products turns its own sums into rows of h while the others still multiply and the next job's copies are on their way.
#pragma once

namespace w1 {

constexpr int BM = 256, BN = kGroupColsW, K = kLatent, STEPS = K / 64, TILES = kExpertHidden / 16;   // TILES: m16 tiles of an expert
constexpr int kWarpsM = 4, kWarps = 8, kThreads = 32 * kWarps, kM16 = 4, kN8 = 8;   // a warp: kM16 m16 tiles x kN8 n8 tiles
constexpr int kTileCodes = STEPS * 512, kTileScales = K, kPer = kExpertHidden / BM;
constexpr int kRing = 4;                                      // 2 kRing <= STEPS + 1: see refill
constexpr int kCodesA = BM * 32, kSlot = kCodesA + BN * 64;   // a step: the weights' codes, the columns'
static_assert(BN == 128 && kCodesA / 16 == 2 * kThreads && BN * 64 / 16 == 2 * kThreads && 2 * kRing <= STEPS + 1);
// h = 0 .. 256 from the bf16 sum: outputs for the bf16 numbers from kActLo on. Below 2^-8 h is under a quarter of the smallest
// step a block that has any codes can have, so 0 does as well; from 61 on it is 256.
constexpr int kActLo = 0x3B7F, kActHi = 0x427F, kActN = kActHi - kActLo + 1;

// Shared memory behind the slots. The scales of 4 steps, two of them in turn: 256 bytes an m16 tile (with expert-s2 the words
// that the products take, 16 bytes for row g and for row g + 8, else as stored), 32 a column. Then for two jobs in turn the 2-bit
// scales as stored, the columns' units and pairs, the expert's scale2 and codes. Then the tables, the jobs, each thread's sources
// and the barriers. An SM gives a CTA at most 99 KiB.
constexpr int kScalesA = BM * 16, kScales = kScalesA + BN * 32, kRaw = 16 * static_cast<int>(kS2W1Tile);
constexpr int kOffScales = kRing * kSlot, kOffRaw = kOffScales + 2 * kScales, kOffUnit = kOffRaw + 2 * kRaw, kOffPair = kOffUnit + 2 * BN * 4;
constexpr int kOffScale2 = kOffPair + 2 * BN * 4, kOffCodes = kOffScale2 + 16, kOffStep = kOffCodes + 16,
              kOffJobs = kOffStep + 1024, kOffClaim = kOffJobs + 64, kOffSource = kOffClaim + 32;
constexpr int kOffBars = kOffSource + kThreads * 16, kBytes = kOffBars + (2 * kRing + 1) * 8;
static_assert(kActN <= 2048 && kBytes + 4096 <= 99 * 1024);

struct Args {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const uint8_t* const* ctab;   // ExpertSet::ctab
    const ExpertTile* qt;         // the tiles of BN columns, and how many
    const int* nq;
    int* next;                    // [2] the jobs claimed so far, the CTAs that are done: 0 before and after the launch
    const int32_t* spair;
    const uint8_t* xq;
    const float* xu;
    uint8_t* hq;
    uint32_t* used;               // MoeGroup::used, hsize
    uint32_t* hsize;
};

__device__ __forceinline__ void bar_init(uint32_t bar, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// The thread arrives when its cp.async up to here have landed
__device__ __forceinline__ void bar_copies(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
                 ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(valid ? 4 : 0) : "memory");
}
// Predicated instructions instead of branches: the epilogue is straight-line code
__device__ __forceinline__ void st64_if(void* p, uint32_t lo, uint32_t hi, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %3, 0;\n @p st.global.v2.u32 [%0], {%1, %2};\n}"
                 ::"l"(p), "r"(lo), "r"(hi), "r"(static_cast<int>(ok)) : "memory");
}
__device__ __forceinline__ void st16_if(void* p, uint32_t v, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p st.global.b16 [%0], %1;\n}"
                 ::"l"(p), "r"(v), "r"(static_cast<int>(ok)) : "memory");
}
__device__ __forceinline__ void add_if(uint32_t* p, uint32_t v, bool ok) {
    asm volatile("{\n .reg .pred p;\n setp.ne.s32 p, %2, 0;\n @p red.global.add.u32 [%0], %1;\n}"
                 ::"l"(p), "r"(v), "r"(static_cast<int>(ok)) : "memory");
}
// 16 bytes of shared memory, read anew at each use
__device__ __forceinline__ ulonglong2 lds16(uint32_t src) {
    ulonglong2 v;
    asm volatile("ld.volatile.shared.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "r"(src) : "memory");
    return v;
}
// threadIdx.x read anew: the compiler would keep what follows from the first one in registers over the K loop
__device__ __forceinline__ int tid_anew() {
    int r;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r) :: "memory");
    return r;
}
// Both bf16 of w held inside kActLo .. kActHi (as whole numbers, so everything negative is kActLo)
__device__ __forceinline__ uint32_t act_index(uint32_t w) {
    uint32_t r;
    asm("max.s16x2 %0, %1, %2;" : "=r"(r) : "r"(w), "r"(kActLo * 0x10001u));
    asm("min.s16x2 %0, %1, %2;" : "=r"(r) : "r"(r), "r"(kActHi * 0x10001u));
    return r;
}
__device__ __forceinline__ uint32_t e4m3x2_from_f32(float lo, float hi) {   // RN, satfinite; lo -> low byte
    uint16_t d;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
    return d;
}

template <bool S2>
__global__ void __launch_bounds__(kThreads, 1) w1_kernel(Args p) {
    using kern::prodcore::sfor;
    constexpr std::true_type yes{};
    constexpr std::false_type no{};
    extern __shared__ __align__(1024) uint8_t sm[];
    __shared__ __align__(1024) uint16_t act_of[2048];   // static: its address is part of a load. 4 KiB, so that the slots lie on rows of banks
    kern::ptx::pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, wm = w % kWarpsM, wn = w / kWarpsM;
    const uint32_t sb = kern::tilecore::smem_addr(sm), full = sb + kOffBars, left = full + 8 * kRing, next = left + 8 * kRing;
    if (tid <= 2 * kRing) bar_init(full + 8 * tid, tid < kRing ? kThreads : tid < 2 * kRing ? kWarps : 1);
    for (int i = tid; i < kActN; i += kThreads)
        act_of[i] = i ? act::to_bf(act::sqrelu(act::bf(static_cast<uint16_t>(kActLo + i)))) : 0;
    if (tid < 128) {   // a block's step q and 1 / q by its scale byte
        const float q = __fmul_rn(__half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(tid), __NV_E4M3))), kA4UnitH);
        reinterpret_cast<float2*>(sm + kOffStep)[tid] = make_float2(q, q > 0.f ? __frcp_rn(q) : 0.f);
    }
    kern::ptx::pdl_wait();
    const int G = static_cast<int>(gridDim.x), J = *p.nq * kPer;
    auto done = [&]() {   // the last CTA leaves the counters as it found them
        if (tid == 0 && atomicAdd(p.next + 1, 1) == G - 1) p.next[0] = 0, p.next[1] = 0;
    };
    if (static_cast<int>(blockIdx.x) >= J) return done();

    // A job: its first slot, its number of columns (0: no job), how many of them the first half has (a half: the columns of one row
    // of warps; the halves share the n8 tiles evenly), its first m16 tile of all the layer's
    auto job_of = [&](const ExpertTile& T, int i) {
        const uint32_t n = min(T.nend - T.n0, BN);
        return make_uint4(T.base + T.n0, n, (((n + 7) >> 3) + 1) / 2 * 8, T.e * TILES + i % kPer * (BM / 16));
    };
    auto job_at = [&](int i) { return i < J ? job_of(p.qt[i / kPer], i) : make_uint4(0u, 0u, 0u, 0u); };
    // What lives longer than a few steps and is not a sum lies in shared memory: the sums and one step's fragments fill the registers
    uint4* const jobs = reinterpret_cast<uint4*>(sm + kOffJobs);
    // A thread's 16-byte pieces of a job's first step: of the weights' codes (two, kWarps tiles apart), of column tid / 4 of the
    // first half and of that column of the second half, from xq on. Bit 0 of these: the column exists.
    const uint32_t me = sb + kOffSource + tid * 16;
    auto set_source = [&](const uint4& T, int j) {
        const int* pair = reinterpret_cast<const int*>(sm + kOffPair) + (j & 1) * BN;
        const uint32_t c = tid >> 2, c1 = c + T.z;
        const bool ok0 = c < min(T.y, T.z), ok1 = c1 < T.y;
        const uint32_t b0 = ok0 ? static_cast<uint32_t>(pair[c] / kExpertsPerToken * kA4X + t * 16) | 1u : 0u;
        const uint32_t b1 = ok1 ? static_cast<uint32_t>(pair[c1] / kExpertsPerToken * kA4X + t * 16) | 1u : 0u;
        const uint8_t* a = p.ctab ? reinterpret_cast<const uint8_t* const*>(sm + kOffCodes)[j & 1] : p.codes + static_cast<size_t>(T.w / TILES) * kExpertCodes;
        a += static_cast<size_t>(T.w % TILES + w) * kTileCodes + lane * 16;
        reinterpret_cast<ulonglong2*>(sm + kOffSource)[tid] = make_ulonglong2(reinterpret_cast<uint64_t>(a), b0 | static_cast<uint64_t>(b1) << 32);
    };
    // Job j's words that its sources need, and its 2-bit scales
    auto ask = [&](const uint4& T, int j) {
        if (tid < BN) cp4(sb + kOffPair + (j & 1) * BN * 4 + tid * 4, p.spair + T.x + tid, tid < static_cast<int>(T.y));
        if (tid == 0) cp4(sb + kOffScale2 + (j & 1) * 4, p.scale2 + 2 * (T.w / TILES), true);
        if (tid == 0 && p.ctab) kern::tilecore::cp8(sb + kOffCodes + (j & 1) * 8, p.ctab + T.w / TILES, true);
        if constexpr (S2)
            if (tid < kRaw / 16)
                kern::tilecore::cp16(sb + kOffRaw + (j & 1) * kRaw + tid * 16, p.scales + static_cast<size_t>(T.w / TILES) * kExpertS2 + static_cast<size_t>(T.w % TILES) * kS2W1Tile + tid * 16, true);
    };
    // They have landed: the columns' units are asked for
    auto ask_units = [&](const uint4& T, int j) {
        if (tid >= BN) return;
        const bool ok = tid < static_cast<int>(T.y);
        const int pair = reinterpret_cast<const int*>(sm + kOffPair)[(j & 1) * BN + tid];
        cp4(sb + kOffUnit + (j & 1) * BN * 4 + tid * 4, p.xu + (ok ? pair / kExpertsPerToken : 0), ok);
    };
    // Group q (4 steps) of job j's 2-bit scales as the words that the products take: 4 blocks of 16 values of one row (tile_core.cuh
    // fp4_sfa). A thread has rows gg and gg + 8 of an m16 tile.
    auto expand = [&](int q, int j) {
        if (tid >= 128) return;
        const int gg = tid & 7, tile = tid >> 3;
        const uint8_t* raw = sm + kOffRaw + (j & 1) * kRaw + tile * static_cast<int>(kS2W1Tile);
        const uint32_t d = reinterpret_cast<const uint32_t*>(raw)[8 * q + gg], b = reinterpret_cast<const uint16_t*>(raw + K / 8)[gg];
        uint4* o = reinterpret_cast<uint4*>(sm + kOffScales + ((j + q) & 1) * kScales + tile * 256) + 2 * gg;
#pragma unroll
        for (int k = 0; k < 2; ++k) {   // the f16 powers of two 2^(E - 15 + step), exact as E4M3
            const uint32_t e = (k ? b >> 8 : b & 0xffu) * 0x10001u, n = d >> (4 * k);
            uint32_t r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t m = n >> (8 * i);
                r[i] = __byte_perm(kern::ptx::f16x2_to_e4m3x2((e + ((m & 3u) | (m & 12u) << 14)) << 10), 0u, 0x1100);
            }
            o[k] = make_uint4(r[0], r[1], r[2], r[3]);
        }
    };
    // Step st of job j into a slot; with every fourth the scales of 4 steps
    auto copies = [&](int slot, int st, int j) {
        const uint32_t d = sb + slot * kSlot + tid * 16;
        const ulonglong2 m = lds16(me);
        const uint32_t m0 = static_cast<uint32_t>(m.y), m1 = static_cast<uint32_t>(m.y >> 32);
        const uint8_t *a = reinterpret_cast<const uint8_t*>(m.x) + st * 512, *b0 = p.xq + (m0 & ~1u), *b1 = p.xq + (m1 & ~1u);
        const bool ok0 = m0 & 1, ok1 = m1 & 1;
        using kern::tilecore::cp16;
        cp16(d, a, true);
        cp16(d + kThreads * 16, a + kWarps * kTileCodes, true);
        cp16(d + kCodesA, b0 + st * 64, ok0);
        cp16(d + kCodesA + kThreads * 16, b1 + st * 64, ok1);
        if ((st & 3) == 0) {
            const int q = st >> 2;
            const uint32_t e = sb + kOffScales + ((j + q) & 1) * kScales;
            cp16(e + kScalesA + (tid >> 2) * 32 + ((tid >> 1) & 1) * (BN * 16) + (tid & 1) * 16, ((tid & 2) ? b1 - 32 : b0) + K + q * 32,
                 (tid & 2) ? ok1 : ok0);
            if constexpr (S2) expand(q, j);
            else {
                const uint4 T = jobs[j & 3];
                cp16(e + tid * 16, p.scales + static_cast<size_t>(T.w / TILES) * kExpertScales +
                     static_cast<size_t>(T.w % TILES + (tid >> 4)) * kTileScales + q * 256 + (tid & 15) * 16, true);
            }
        }
        bar_copies(full + 8 * slot);
    };

    // Which weight pieces (16 bytes: row g' of an m16 tile and row g' + 8, a quarter of the step) lane (g, t) puts into its row g of
    // the mi-th product: any row can stand in any row of a product, so a lane takes g' = 4 (g % 2) + mi of the warp's tile g / 2.
    // Lanes g and g ^ 1 then hold a block of 16 outputs, and the warp the 64 outputs of one step of h.
    const int tl0 = 4 * wm + (g >> 1), gp0 = 4 * (g & 1);
    const uint8_t* la = sm + tl0 * 512 + (gp0 * 4 + t) * 16;
    const uint8_t* ls = sm + kOffScales + tl0 * 256 + (2 * gp0 + (S2 ? t & 1 : 0)) * 16;
    const uint8_t* lb = sm + kCodesA + (wn * 64 + g) * 64 + t * 16;
    const uint8_t* lr = sm + kOffScales + kScalesA + (wn * 64 + g) * 32;

    float cur[kM16][kN8][4];
    {
        const int b = static_cast<int>(blockIdx.x);
        const uint4 T = job_at(b);
        if (tid == 0) jobs[0] = T, jobs[1] = job_at(G + b);
        ask(T, 0);
        kern::tilecore::cp_commit();
        kern::tilecore::cp_wait<0>();
        __syncthreads();   // also: the barriers and tables are set up
        ask_units(T, 0);
        set_source(T, 0);
        __syncthreads();
        for (int i = 0; i < kRing - 1; ++i) copies(i, i, 0);
    }
    int slot = 0, phase = 0;   // of the step that this warp is at
    for (int j = 0;; ++j) {    // the j-th job of this CTA
        const bool more = jobs[(j + 1) & 3].y != 0;
        int claimed = 0;   // the job after the next one
        if (more && tid == 0) claimed = 2 * G + atomicAdd(p.next, 1);
        // the warp's columns: the first one and how many
        auto columns = [&](const uint4& T) {
            return wn ? make_int2(T.z, max(static_cast<int>(T.y - T.z), 0)) : make_int2(0, min(T.y, T.z));
        };
        const int na = (columns(jobs[j & 3]).y + 7) >> 3;   // the warp's n8 tiles
#pragma unroll
        for (int mi = 0; mi < kM16; ++mi)
#pragma unroll
            for (int ni = 0; ni < kN8; ++ni) cur[mi][ni][0] = cur[mi][ni][1] = cur[mi][ni][2] = cur[mi][ni][3] = 0.f;

        auto leave = [&](int s) {
            __syncwarp();
            if (lane == 0) bar_arrive(left + 8 * s);
        };
        // At step st: the slot of the step before gets the step kRing - 1 ahead. Step 1 asks for the next job, when nobody is at the
        // job before this one any more; that has landed with step kRing, and is needed for the next job's first copies.
        auto refill = [&](int st) {
            const int s = slot ? slot - 1 : kRing - 1, ph = slot ? phase : phase ^ 1;
            if (j + st > 0) bar_wait(left + 8 * s, ph);
            constexpr int first = STEPS + 1 - kRing;
            if (st >= first && !more) return;
            if (st == 1 && more) {
                ask(jobs[(j + 1) & 3], j + 1);
                if (tid == 0) {
                    *reinterpret_cast<int*>(sm + kOffClaim + 16) = claimed;
                    kern::tilecore::cp16(sb + kOffClaim, p.qt + claimed / kPer, claimed < J);
                }
            }
            if (st == first) ask_units(jobs[(j + 1) & 3], j + 1), set_source(jobs[(j + 1) & 3], j + 1);
            if (st < first) copies(s, st + kRing - 1, j);
            else copies(s, st - first, j + 1);
        };
        auto advance = [&]() {
            if (++slot == kRing) slot = 0, phase ^= 1;
        };
        // The K loop of NN n8 tiles
        auto run = [&](auto nn) {
            constexpr int NN = decltype(nn)::value;
            uint32_t A[kM16][4], A2[kM16][4], S[kM16], S2w[kM16];   // this step's fragments and those of the next one
            uint4 B[NN], B2;
            uint2 Q[NN], Q2;
            auto load_a = [&](int s, int st, uint32_t (&a)[kM16][4], uint32_t (&sf)[kM16]) {
#pragma unroll
                for (int mi = 0; mi < kM16; ++mi) {
                    const uint4 v = *reinterpret_cast<const uint4*>(la + s * kSlot + mi * 64);
                    a[mi][0] = v.x, a[mi][1] = v.y, a[mi][2] = v.z, a[mi][3] = v.w;
                    const uint8_t* e = ls + ((j + (st >> 2)) & 1) * kScales + (st & 3) * 4 + mi * 32;
                    if constexpr (S2) sf[mi] = *reinterpret_cast<const uint32_t*>(e);
                    else sf[mi] = kern::tilecore::fp4_sfa(*reinterpret_cast<const uint32_t*>(e), *reinterpret_cast<const uint32_t*>(e + 16), t);
                }
            };
            auto load_b = [&](int ni, int s, int st, uint4& b, uint2& q) {   // both terms' codes and scales
                b = *reinterpret_cast<const uint4*>(lb + s * kSlot + ni * 512);
                q = *reinterpret_cast<const uint2*>(lr + ((j + (st >> 2)) & 1) * kScales + (st & 3) * 8 + ni * 256);
            };
            // Behind the loads of a fragment stand the 8 products of the n8 tile before it
            auto step = [&](int st, auto more_steps) {
                constexpr bool NEXT = decltype(more_steps)::value;
                sfor<NN>([&](auto kk) {
                    constexpr int ni = decltype(kk)::value;
                    if constexpr (ni + 1 < NN) {
                        load_b(ni + 1, slot, st, B[ni + 1], Q[ni + 1]);
                        if constexpr (ni + 2 == NN) leave(slot);
                    } else if constexpr (NEXT) {
                        const int n = slot + 1 == kRing ? 0 : slot + 1;
                        bar_wait(full + 8 * n, n ? phase : phase ^ 1);
                        load_a(n, st + 1, A2, S2w), load_b(0, n, st + 1, B2, Q2);
                        if constexpr (NN == 1) leave(n);
                    }
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) kern::tilecore::mma_fp4(cur[mi][ni], make_uint4(A[mi][0], A[mi][1], A[mi][2], A[mi][3]), B[ni].x, B[ni].y, S[mi], Q[ni].x);
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) kern::tilecore::mma_fp4(cur[mi][ni], make_uint4(A[mi][0], A[mi][1], A[mi][2], A[mi][3]), B[ni].z, B[ni].w, S[mi], Q[ni].y);
                    if constexpr (ni == (NN > 1 ? 1 : 0)) refill(st);
                });
                advance();
                if constexpr (NEXT) {
                    B[0] = B2, Q[0] = Q2;
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) {
                        S[mi] = S2w[mi];
#pragma unroll
                        for (int q = 0; q < 4; ++q) A[mi][q] = A2[mi][q];
                    }
                }
            };
            load_a(slot, 0, A, S), load_b(0, slot, 0, B[0], Q[0]);
            if constexpr (NN == 1) leave(slot);
#pragma unroll 1
            for (int st = 0; st < STEPS - 1; ++st) step(st, yes);
            step(STEPS - 1, no);
        };
        bar_wait(full + 8 * slot, phase);
        if (na > 0) {
            sfor<kN8>([&](auto k) {
                if (na == decltype(k)::value + 1) run(std::integral_constant<int, decltype(k)::value + 1>{});
            });
        } else {   // no column of its own: the warp's part of the copies
#pragma unroll 1
            for (int st = 0; st < STEPS; ++st) {
                if (st > 0) bar_wait(full + 8 * slot, phase);
                leave(slot);
                refill(st);
                advance();
            }
        }
        if (tid == 0 && more) {
            const int c = *reinterpret_cast<const int*>(sm + kOffClaim + 16);
            jobs[(j + 2) & 3] = c < J ? job_of(*reinterpret_cast<const ExpertTile*>(sm + kOffClaim), c) : make_uint4(0u, 0u, 0u, 0u);
            bar_arrive(next);
        }

        // The outputs of NE n8 tiles: h = squared ReLU of the sum times scale2 times the row's unit, then a4.cuh's two terms of it.
        // Straight-line code, so half of it where the job has no more.
        auto store = [&](auto ne) {
            constexpr int NE = decltype(ne)::value;
            const int tid = tid_anew();
            const int lane = tid & 31, g = lane >> 2, t = lane & 3, wm = (tid >> 5) % kWarpsM, tl = g >> 1;
            const uint4 T = jobs[j & 3];
            const int2 mine = columns(T);
            const int c0 = mine.x + 2 * t, cend = mine.x + mine.y;
            const float s2 = reinterpret_cast<const float*>(sm + kOffScale2)[j & 1];
            const float* unit = reinterpret_cast<const float*>(sm + kOffUnit) + (j & 1) * BN + c0;
            float v[NE][2][8];   // rows g' .. g' + 3, g' + 8 .. g' + 11
#pragma unroll
            for (int ni = 0; ni < NE; ++ni) {
                const float2 u = *reinterpret_cast<const float2*>(unit + 8 * ni);
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const float f = __fmul_rn(s2, q ? u.y : u.x);   // scale2 is a power of two: the order of the products does not matter
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const float a = cur[i & 3][ni][q + (i >> 2) * 2], b = cur[(i & 3) + 1][ni][q + (i >> 2) * 2];
                        const uint32_t x = act_index(kern::ptx::pack_bf16(__fmul_rn(a, f), __fmul_rn(b, f)));
                        v[ni][q][i] = act::bf(act_of[(x & 0xffffu) - kActLo]);
                        v[ni][q][i + 1] = act::bf(act_of[(x >> 16) - kActLo]);
                    }
                }
            }
            const float2* steps = reinterpret_cast<const float2*>(sm + kOffStep);
            constexpr float s6 = 6.f * kA4UnitH, r6 = 1.f / s6;
            uint32_t c[NE][2][2], kbs[NE];   // [term]: rows g' .. in the lower half, g' + 8 .. in the upper; the scale bytes [term][q]
#pragma unroll
            for (int term = 0; term < 2; ++term) {
                float a[NE][2];
#pragma unroll
                for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        float m = fabsf(v[ni][q][0]);
#pragma unroll
                        for (int i = 1; i < 8; ++i) m = fmaxf(m, fabsf(v[ni][q][i]));
                        a[ni][q] = m;
                    }
#pragma unroll
                for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                    for (int q = 0; q < 2; ++q) a[ni][q] = fmaxf(a[ni][q], __shfl_xor_sync(0xffffffffu, a[ni][q], 4));
#pragma unroll
                for (int ni = 0; ni < NE; ++ni) {
                    float d[2];   // a / s6, rounded once; for the first term the plain product has the same scale bytes (tests/nano/w1_a4.cpp)
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        d[q] = __fmul_rn(a[ni][q], r6);
                        if (term) d[q] = __fmaf_rn(__fmaf_rn(-d[q], s6, a[ni][q]), r6, d[q]);
                    }
                    const uint32_t kb = e4m3x2_from_f32(d[0], d[1]);
                    kbs[ni] = term ? kbs[ni] | kb << 16 : kb;
#pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        const float2 u = steps[(kb >> (8 * q)) & 0x7fu];
                        float(&x)[8] = v[ni][q];
                        const uint32_t w = kern::a4::codes8(x, u.y);
                        if (term == 0) {   // the residual, each operation rounded, as a4.cuh's term
                            uint32_t d[4];
                            kern::tilecore::e2m1x8_to_f16x2(w, d);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&d[i]));
                                x[2 * i] = __fsub_rn(x[2 * i], __fmul_rn(y.x, u.x));
                                x[2 * i + 1] = __fsub_rn(x[2 * i + 1], __fmul_rn(y.y, u.x));
                            }
                        }
                        c[ni][q][term] = term && !(u.x > 0.f) ? 0u : w;   // a block without a step has the codes 0, not -0
                    }
                }
            }
            // The 64 bytes of a step: the words of 8 values (tile tl of the warp's 4, rows 8 h ..) at 16 (2 (tl & 1) + h) + 8 term +
            // 4 (tl >> 1). Lane g gets both terms' words with h = g & 1 from lane g ^ 1, then tiles tl and tl ^ 2 share the terms.
            const bool h = (g & 1) != 0, up = (tl & 2) != 0;
            const int m16 = T.w % TILES + 4 * wm;
            const uint32_t sgive = h ? 0x5410u : 0x7632u, sw0 = h ? 0x3254u : 0x5410u, sw1 = h ? 0x3276u : 0x7610u;
            uint8_t* row = p.hq + static_cast<size_t>(T.x + c0) * kA4H;
            uint8_t* rc = row + m16 / 4 * 64 + 16 * (2 * (tl & 1) + (h ? 1 : 0)) + (up ? 8 : 0);
            const uint32_t bit = (g & 1) + 2 * (tl & 1);   // the byte of kbs this lane stores: column q = g & 1, term tl & 1
            const uint32_t psel = (tl & 1) ? (bit << 4) | (bit + 4) : ((bit + 4) << 4) | bit;
            uint8_t* rs = row + (g & 1) * kA4H + kExpertHidden + m16 / 16 * 32 + (m16 / 4 & 3) * 8 + 4 * (tl & 1) + 2 * (tl >> 1);
#pragma unroll
            for (int ni = 0; ni < NE; ++ni) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const uint32_t c0w = c[ni][q][0], c1w = c[ni][q][1];
                    // to lane g ^ 1: the half that belongs to its rows
                    const uint32_t give = __byte_perm(c0w, c1w, sgive);
                    const uint32_t got = __shfl_xor_sync(0xffffffffu, give, 4);
                    const uint32_t w0 = __byte_perm(c0w, got, sw0);
                    const uint32_t w1 = __byte_perm(c1w, got, sw1);
                    const uint32_t o = __shfl_xor_sync(0xffffffffu, up ? w0 : w1, 16);
                    st64_if(rc + (ni * 8 + q) * kA4H, up ? o : w0, up ? w1 : o, c0 + ni * 8 + q < cend);
                }
                st16_if(rs + ni * 8 * kA4H, __byte_perm(kbs[ni], __shfl_xor_sync(0xffffffffu, kbs[ni], 8), psel), c0 + ni * 8 + (g & 1) < cend);
            }
            // The units with a code in any of the warp's columns (those without a pair have none): a lane has 8 of a tile's 16, and
            // of four lanes each half of the warp makes a word
            uint32_t any = 0;
#pragma unroll
            for (int ni = 0; ni < NE; ++ni) any |= c[ni][0][0] | c[ni][0][1] | c[ni][1][0] | c[ni][1][1];
            any = code_bits(any);
            any = ((any & 15u) | (any & 240u) << 4) << (4 * (g & 1) + 16 * (tl & 1));
#pragma unroll
            for (int o = 1; o < 16; o <<= 1) any |= __shfl_xor_sync(0xffffffffu, any, o);
            if ((lane & 15) == 0) atomicOr(p.used + T.w / TILES * kUsedWords + m16 / 4 * 2 + (tl >> 1), any);
            // The columns' sizes, of the warp's 4 blocks each: lane g has column q = g & 1
#pragma unroll
            for (int ni = 0; ni < NE; ni += 2) {
                uint2 z = block_sizes2((kbs[ni] >> (8 * (g & 1)) & 0xffu) | (kbs[ni + 1] >> (8 * (g & 1)) & 0xffu) << 8);
#pragma unroll
                for (int o = 8; o < 32; o <<= 1) z.x += __shfl_xor_sync(0xffffffffu, z.x, o), z.y += __shfl_xor_sync(0xffffffffu, z.y, o);
                uint32_t* to = p.hsize + T.x + c0 + 8 * ni + (g & 1);
                add_if(to, z.x, lane < 8 && c0 + 8 * ni + (g & 1) < cend);
                add_if(to + 8, z.y, lane < 8 && c0 + 8 * ni + 8 + (g & 1) < cend);
            }
        };
        if (na > kN8 / 2) store(std::integral_constant<int, kN8>{});
        else if (na > 0) store(std::integral_constant<int, kN8 / 2>{});
        if (!more) break;
        bar_wait(next, j & 1);
    }
    done();
}

template <bool S2>
cudaError_t launch(const Args& a, cudaStream_t s) {
    static bool attr = false;
    if (!attr) {
        if (const cudaError_t e = cudaFuncSetAttribute(w1_kernel<S2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes); e != cudaSuccess) return e;
        attr = true;
    }
    return kern::prodcore::launch(w1_kernel<S2>, kSMs, kThreads, kBytes, s, true, a);
}

}  // namespace w1
