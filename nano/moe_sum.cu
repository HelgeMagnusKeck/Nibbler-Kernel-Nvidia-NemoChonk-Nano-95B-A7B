// moe_sum.cu - moe_sum.h: the second product of a prompt chunk's routed experts, its outputs summed in the L2 cache.
//
// A job is a tile: 256 of an expert's 768 outputs x up to 128 of its pairs. One CTA an SM runs for the whole launch, its
// 4 x 2 warps with 64 outputs x 64 pairs of a job each. A job is claimed from a counter a few groups of steps before the
// one before it ends, so that no SM waits for another one at the end. The three jobs of a tile run at about the same time
// and find each other's h in the L2, tiles of one expert each other's weights.
//
// The K steps (64 hidden units) of all the jobs run through a ring of 4 slots in shared memory, and no step has a
// barrier of the CTA. A slot has two mbarriers: `full` ends a phase when the copies of all the threads have landed in
// it, `left` when each warp has its last operands of it in registers. One step after leaving a slot a warp waits for the
// others to leave it too and copies its share of the slot's next step, 3 steps ahead of its own: of the next job at the
// end of this one. Every warp leaves and fills every slot, also one that has no pair in the job, so nobody can wait for
// ever.
//
// The weights are by far the most that a job reads, and the memory's speed is the limit. A hidden unit that none of the
// expert's pairs uses adds 0 to every output: its weights are not read. The others are asked for one group of 4 steps
// before the copies need them, since the memory answers later than the ring looks ahead.
#include <algorithm>
#include <utility>
#include <type_traits>

#include "kern/prod/ptx.cuh"
#include "nano/moe_sparse.cuh"
#include "nano/moe_sum.h"
#include "nano/moe_used.cuh"
#include "nano/pdl.cuh"

namespace fp4::nano::k {

namespace {

using namespace sparse;

constexpr int kSMs = 48;
constexpr int kBM = 256, kBN = 128;       // a tile's outputs and pairs
constexpr int kSlices = kLatent / kBM;    // jobs of a tile
static_assert(kBN == kGroupColsW);

// The sums are whole numbers in 16 bits. They count in steps of the row's own (SumStep). A pair's size is the measure of
// what it can add: w |h|' |W|, with |W| the length of the longest row of the expert's matrix and |h|' that of the vector
// of h's largest values, one of each block of 16, as the block scales of h's row give them. Every pair of a row gets a
// share of the 16 bits in proportion to its size, wide enough for kSumRoom sizes, and adds half + rint(w y / step), held
// inside 0 .. 2 half: half is its share. So the ten numbers of a word cannot leave 16 bits at any time, whatever the
// values are, and four words are one 64-bit addition. The reader takes off the halves of the row's pairs.
constexpr float kSumRoom = 1.f;
constexpr float kSumShare = 32740.f;   // the halves of a row's pairs together: with a half of at least 1 each below 2^15

struct PairSize {
    float size;
    int slot;
};

// ------------------------------------------------------------------------------------------------ plan

// The slab and the counter of the jobs to zero, and every pair's size.
__global__ void __launch_bounds__(256) sum_sizes_kernel(int4* __restrict__ slab, int n16, const MoeGroup g, const float* __restrict__ wts,
                                                        const float* __restrict__ len, int npairs, MoeSum m) {
    gpu::pdl_trigger();
    const int tid = threadIdx.x, B = blockIdx.x, G = gridDim.x;
    // the end of the kernel before may still run: nothing it reads or writes lies here
    for (int i = B * 256 + tid; i < n16; i += G * 256) slab[i] = make_int4(0, 0, 0, 0);
    gpu::pdl_wait();
    if (B == 0 && tid == 0) *m.next = 0;
    PairSize* const out = static_cast<PairSize*>(m.pairs);
    static_assert(kSizeUnit == 64.f);
    for (int s = B * 256 + tid; s < npairs; s += G * 256) {
        const int p = g.spair[s];
        // a block's largest value is 6 scales (E2M1's largest code) of the unit
        out[p] = {wts[p] * (sqrtf(static_cast<float>(g.hsize[s])) * (6.f * kA4UnitH / 8.f) * len[g.sexp[s]]), s};
    }
}

// The rows' steps, and what the products need of a pair. The sizes are added in the order of the ranks.
__global__ void __launch_bounds__(256) sum_steps_kernel(const float* __restrict__ wts, int n, MoeSum m) {
    pdl_begin();
    const int r = blockIdx.x * 256 + threadIdx.x;
    if (r >= n) return;
    const PairSize* p = static_cast<const PairSize*>(m.pairs) + static_cast<size_t>(r) * kExpertsPerToken;
    PairSize b[kExpertsPerToken];
    float w[kExpertsPerToken], sum = 0.f;
#pragma unroll
    for (int k = 0; k < kExpertsPerToken; ++k) b[k] = p[k], w[k] = wts[static_cast<size_t>(r) * kExpertsPerToken + k];
#pragma unroll
    for (int k = 0; k < kExpertsPerToken; ++k) sum += b[k].size;
    sum = fmaxf(sum, 1e-30f);   // a row whose h are all 0
    const float u = sum * (kSumRoom / kSumShare);
    int zero = 0;
#pragma unroll
    for (int k = 0; k < kExpertsPerToken; ++k) {
        const int half = max(static_cast<int>(b[k].size / sum * kSumShare), 1);
        zero += half;
        m.tw[b[k].slot] = {static_cast<uint32_t>(r) | static_cast<uint32_t>(half) << 17, w[k] / (u * static_cast<float>(2 * half))};
    }
    m.step[r] = {u, static_cast<float>(zero)};
}

// CTA e: a thread takes 8 outputs, all units of one chain after the other.
__global__ void __launch_bounds__(kLane) w2_length_kernel(ExpertSet a, float* __restrict__ len) {
    __shared__ float top[kLane / 32];
    const int e = blockIdx.x, li = threadIdx.x;
    const uint8_t* wc = expert_codes(a.codes, a.ctab, e) + kExpertMatCodes + 4 * li;
    float sum[8] = {};
    for (int c = 0; c < kGroups; ++c) {
        S2Thread st{};
        if (a.s2) st = s2_load(a.scales + static_cast<size_t>(e) * kExpertS2 + kS2W1, a.esc, c, li);
        for (int i = 0; i < kChainBlocks; ++i) {
            float sq[8] = {};
            const int b = c + kGroups * i;
            for (int u = 0; u < 32; ++u) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(wc + static_cast<size_t>(32 * b + u) * kUnitBytes);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t m = (w >> (4 * k)) & 7u;   // E2M1: 0, .5, 1, 1.5, 2, 3, 4, 6
                    const float v = m < 4 ? 0.5f * m : m == 7 ? 6.f : static_cast<float>(m - 2);
                    sq[k] += v * v;
                }
            }
            const uint32_t d = a.s2 && !st.esc ? s2_steps(st, i) : 0u;
            uint2 raw{};
            if (!a.s2) raw = *reinterpret_cast<const uint2*>(a.scales + static_cast<size_t>(e) * kExpertScales + kExpertMatScales + static_cast<size_t>(b) * kLatent + 8 * li);
            else if (st.esc) raw = reinterpret_cast<const uint2*>(st.esc)[i];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float s;
                if (a.s2 && !st.esc) {
                    const uint32_t x = (((k < 4 ? st.b0 : st.b1) >> (8 * (k & 3))) & 255u) + ((d >> ((k & 1) * 8 + 2 * (k >> 1))) & 3u);
                    s = __uint_as_float((x + 112u) << 23);   // 2^(x - 15)
                } else {
                    s = e4m3f(((k < 4 ? raw.x : raw.y) >> (8 * (k & 3))) & 255u);
                }
                sum[k] += sq[k] * (s * s);
            }
        }
    }
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, sum[k]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((li & 31) == 0) top[li >> 5] = m;
    __syncthreads();
    if (li == 0) len[e] = sqrtf(fmaxf(top[0], fmaxf(top[1], top[2]))) * a.scale2[2 * e + 1];
}

// ------------------------------------------------------------------------------------------------ products

struct SumArgs {
    const uint8_t* codes;
    const uint8_t* scales;   // the 2-bit form (expert_s2) with its escape table, or a byte a block
    const uint8_t* esc;
    const uint8_t* const* ctab;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;           // the number of tiles
    int* next;               // jobs claimed
    const uint8_t* hq;
    const SumSlot* tw;
    uint16_t* slab;
    const uint32_t* used;    // [experts][128]: the hidden units that any of the expert's pairs uses
};

namespace ring {

constexpr int kWarpsM = 4, kWarps = 8, kThreads = 32 * kWarps, kM16 = 4, kN8 = 8;   // a warp: 4 m16 tiles x 8 n8 tiles
// A slot, one step: codes [64 units][128], unit u's 16-byte piece c at u 128 + 16 (c ^ 2 ((u / 8) & 3)); h's codes
// [128 pairs][64]; the weights' scale words [2 blocks][32][8] of outputs 8 i .. 8 i + 7; h's scales [128][8]
constexpr int kOffH = 64 * (kBM / 2), kOffWs = kOffH + kBN * 64, kOffHs = kOffWs + 2 * kBM, kSlot = kOffHs + kBN * 8;
// Behind the slots two jobs' bases of the 2-bit scales [8 chains][32][8] and SumSlots, their scale2, a ring of 4 jobs,
// the tile and number of the job claimed last, a thread's Source, the barriers (full [4], left [4], next)
constexpr int kBases = 8 * kGroups * (kBM / 8);
constexpr int kOffBase = 4 * kSlot, kOffTw = kOffBase + 2 * kBases, kOffScale2 = kOffTw + 2 * kBN * 8, kOffJobs = kOffScale2 + 16;
constexpr int kUsed = kExpertHidden / 8;
constexpr int kOffClaim = kOffJobs + 64, kOffSource = kOffClaim + 32, kOffUsed = kOffSource + kThreads * 32, kOffBars = kOffUsed + 2 * kUsed;
#ifdef _WIN32
constexpr int kBytes = kOffBars + 80;
#else
constexpr int kOffHere = kOffBars + 80, kBytes = kOffHere + 4 * kThreads;   // where a thread's copies of h go in slot 0
#endif
constexpr int kStepsK = kExpertHidden / 64, kSteps4 = kStepsK / 4;
static_assert(kSteps4 % 2 == 0, "every job's phases of the slots begin with parity 0");
static_assert(kSteps4 == kChainBlocks, "4 steps are one block of each of the 8 chains");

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
__device__ __forceinline__ uint64_t l2_last() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint64_t l2_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, bool valid, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void prefetch(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p) : "memory"); }
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(dst), "l"(src), "r"(valid ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
// Predicated instructions instead of branches: the epilogue is straight-line code
__device__ __forceinline__ void add64_if(void* p, uint32_t lo, uint32_t hi, uint64_t pol, bool ok) {
    asm volatile("{\n .reg .pred p;\n .reg .b64 v;\n setp.ne.s32 p, %4, 0;\n mov.b64 v, {%1, %2};\n"
                 " @p red.relaxed.gpu.global.add.L2::cache_hint.u64 [%0], v, %3;\n}"
                 ::"l"(p), "r"(lo), "r"(hi), "l"(pol), "r"(static_cast<int>(ok)) : "memory");
}
// threadIdx.x read anew: the compiler would keep what follows from the first one in registers over the K loop
__device__ __forceinline__ int tid_anew() {
    int r;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r) :: "memory");
    return r;
}
// 16 bytes of shared memory, read anew at each use
__device__ __forceinline__ ulonglong2 lds16(uint32_t src) {
    ulonglong2 v;
    asm volatile("ld.volatile.shared.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "r"(src) : "memory");
    return v;
}
#ifndef _WIN32
// 4 bytes of shared memory, read anew at each use
__device__ __forceinline__ uint32_t lds4(uint32_t src) {
    uint32_t v;
    asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(src) : "memory");
    return v;
}
#endif
// a b + c held inside 0 .. 1 (0 for a NaN)
__device__ __forceinline__ float fma_sat(float a, float b, float c) {
    float r;
    asm("fma.rn.sat.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
template <int N, class F>
__device__ __forceinline__ void sfor(F&& f) {
    [&]<int... I>(std::integer_sequence<int, I...>) { (f(std::integral_constant<int, I>{}), ...); }(std::make_integer_sequence<int, N>{});
}

}  // namespace ring

template <bool kS2>
__global__ void __launch_bounds__(ring::kThreads, 1) sum_w2_kernel(SumArgs p) {
    using namespace ring;
    constexpr std::true_type yes{};
    constexpr std::false_type no{};
    extern __shared__ __align__(16) uint8_t sm[];
    gpu::pdl_trigger();
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3, wm = w % kWarpsM, wn = w / kWarpsM;
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm)), full = sb + kOffBars, left = full + 32, next = full + 64;
    if (tid < 9) bar_init(full + 8 * tid, tid < 4 ? kThreads : tid < 8 ? kWarps : 1);
    gpu::pdl_wait();
    const int G = static_cast<int>(gridDim.x), J = p.nq[0] * kSlices;
    if (static_cast<int>(blockIdx.x) >= J) return;
    const uint64_t keep = l2_last(), pass = l2_first();

    // A job: its first slot, its number of pairs (0: no job), how many of them the first half has (a half: the pairs of
    // one row of warps; the halves share the n8 tiles evenly), 4 x its expert + which of the 3 slices of outputs
    auto job_of = [&](const uint4& T, int i) {
        const uint32_t n = min(T.z - T.y, static_cast<uint32_t>(kBN));
        return make_uint4(T.w + T.y, n, (((n + 7) >> 3) + 1) / 2 * 8, 4 * T.x + i % kSlices);
    };
    auto job_at = [&](int i) {
        return i < J ? job_of(*reinterpret_cast<const uint4*>(p.qt + i / kSlices), i) : make_uint4(0u, 0u, 0u, 0u);
    };
    // What lives longer than a few steps and is not a sum lies in shared memory: the sums and one step's operands fill
    // the registers
    uint4* const jobs = reinterpret_cast<uint4*>(sm + kOffJobs);
    // The addresses of a thread's pieces of a job's first step: of the weights' codes (two, 32 units apart); of h's codes
    // of a pair of the first half, and of one of the second; of scale words, the weights' (threads 0 .. 63) or h's
    // (64 .. 191). Bit 0 of an address of h: the pair exists
    const uint32_t me = sb + kOffSource + tid * 32;
    auto s2_area = [&](const uint4& T) { return p.scales + static_cast<size_t>(T.w >> 2) * kExpertS2 + kS2W1; };
    auto set_source = [&](const uint4& T) {
        const uint32_t c = tid >> 2, e = T.w >> 2, sl = T.w & 3;
        const uint8_t* a = expert_codes(p.codes, p.ctab, static_cast<int>(e)) + kExpertMatCodes + sl * (kBM / 2) + (tid >> 3) * kUnitBytes + (tid & 7) * 16;
        const uint8_t* b0 = p.hq + static_cast<size_t>(T.x + c) * kA4H + (tid & 3) * 16;
        const uint8_t* b1 = b0 + static_cast<size_t>(T.z) * kA4H;
        uint64_t s;
        if (tid < 64) {
            const int li = tid & 31;
            s = reinterpret_cast<uint64_t>(kS2 ? s2_area(T) + kS2W2Bases + 32 * (sl * 32 + li)
                                               : p.scales + static_cast<size_t>(e) * kExpertScales + kExpertMatScales + sl * kBM + 8 * li);
        } else {
            const uint32_t i = tid & 63, col = tid < 128 ? i : T.z + i;
            s = reinterpret_cast<uint64_t>(p.hq + static_cast<size_t>(T.x + col) * kA4H + kExpertHidden) |
                (tid < 128 ? col < min(T.y, T.z) : col < T.y);
        }
        ulonglong2* m = reinterpret_cast<ulonglong2*>(sm + kOffSource) + 2 * tid;
        m[0] = make_ulonglong2(reinterpret_cast<uint64_t>(a), reinterpret_cast<uint64_t>(b0) | (c < min(T.y, T.z)));
        m[1] = make_ulonglong2(reinterpret_cast<uint64_t>(b1) | (c + T.z < T.y), s);
    };
    // The bases of job j's scales: before its first copies, and only when no warp is in the job before the last any more
    auto base_piece = [&](const uint4& T) { return s2_area(T) + 8 * (kLane * (tid >> 4) + 32 * (T.w & 3)) + 16 * (tid & 15); };
    auto ask = [&](const uint4& T, int j) {
        if constexpr (kS2)
            if (tid < kBases / 16) cp16(sb + kOffBase + (j & 1) * kBases + tid * 16, base_piece(T), true);
        if (tid < kUsed / 16) cp16(sb + kOffUsed + (j & 1) * kUsed + tid * 16, p.used + (T.w >> 2) * (kUsed / 4) + tid * 4, true);
    };
    // What its end needs
    auto ask_end = [&](const uint4& T, int j) {
        if (tid == 0) cp4(sb + kOffScale2 + (j & 1) * 4, p.scale2 + 2 * (T.w >> 2) + 1);
        if (tid < kBN) cp8(sb + kOffTw + (j & 1) * (kBN * 8) + tid * 8, p.tw + T.x + tid, tid < static_cast<int>(T.y));
    };
    // Step i of group kg into slot i, for a job whose bases lie at parity jp
    auto copies = [&](auto ii, int kg, int jp) {
        constexpr int i = decltype(ii)::value;
        const uint32_t d = sb + i * kSlot;
        const ulonglong2 m0 = lds16(me), m1 = lds16(me + 16);
        const uint8_t* a = reinterpret_cast<const uint8_t*>(m0.x) + static_cast<size_t>(256 * kg + 64 * i) * kUnitBytes;
        const uint8_t *b0 = reinterpret_cast<const uint8_t*>(m0.y & ~1ull), *b1 = reinterpret_cast<const uint8_t*>(m1.x & ~1ull);
        const uint32_t da = d + (tid >> 3) * (kBM / 2) + 16 * ((tid & 7) ^ (2 * ((tid >> 6) & 3)));
        // a unit that no pair of the expert uses has h = 0 everywhere: its weights are not read
        const uint2 us = *reinterpret_cast<const uint2*>(sm + kOffUsed + jp * kUsed + (4 * kg + i) * 8);
        cp16h(da, a, (us.x >> (tid >> 3)) & 1u, pass);
        cp16h(da + 32 * (kBM / 2), a + 32 * kUnitBytes, (us.y >> (tid >> 3)) & 1u, pass);
        // The same step of the next group goes to the L2: the memory answers later than the ring looks ahead
        if (kg + 1 < kSteps4 && (tid & 7) == 0) {
            const uint2 un = *reinterpret_cast<const uint2*>(sm + kOffUsed + jp * kUsed + (4 * kg + 4 + i) * 8);
            if ((un.x >> (tid >> 3)) & 1u) prefetch(a + 256 * kUnitBytes);
            if ((un.y >> (tid >> 3)) & 1u) prefetch(a + 288 * kUnitBytes);
        }
#ifdef _WIN32
        const uint32_t dh = d + kOffH + tid * 16;
#else
        // From shared memory: CUDA 13.0's ptxas splits an address that it can see through into a thread's register and a
        // uniform one, and names the wrong uniform registers in a copy that has both this and a cache policy
        const uint32_t dh = lds4(sb + kOffHere + 4 * tid) + i * kSlot;
#endif
        cp16h(dh, b0 + kg * 256 + i * 64, (m0.y & 1) != 0, pass);
        cp16h(dh + kThreads * 16, b1 + kg * 256 + i * 64, (m1.x & 1) != 0, pass);
        if (tid < 64) {
            const int c = 2 * i + (tid >> 5);   // the chain
            const uint8_t* s = reinterpret_cast<const uint8_t*>(m1.y);
            if constexpr (kS2) {
                const uint2 b = *reinterpret_cast<const uint2*>(sm + kOffBase + jp * kBases + (c * 32 + (tid & 31)) * 8);
                s = (b.x & 0xFFu) == 0xFFu ? p.esc + static_cast<size_t>(b.y) * kS2EscBytes + 8 * kg : s + 32 * kLane * c + 8 * (kg >> 2);
            } else {
                s += static_cast<size_t>(kGroups * kg + c) * kLatent;
            }
            cp8(d + kOffWs + tid * 8, s, true);
        } else if (tid < 192) {
            cp8(d + kOffHs + (tid - 64) * 8, reinterpret_cast<const uint8_t*>(m1.y & ~1ull) + kg * 32 + i * 8, (m1.y & 1) != 0);
        }
        bar_copies(full + 8 * i);
    };

    // This lane's code words: unit 8 t + c (+ 32) at coff + (8 t + c) 128; its rows of the mi-th product are the outputs
    // 8 g + 2 mi and + 1 of the warp's 64, whose scales are bytes 2 mi + (t & 1) of the 8 of a block
    const uint8_t* la = sm + 16 * ((2 * wm + (g >> 2)) ^ (2 * t)) + 4 * (g & 3) + 8 * t * (kBM / 2);
    const uint8_t* ls = sm + kOffWs + (8 * wm + g) * 8;
    const uint8_t* lt = sm + kOffBase + (8 * wm + g) * 8;
    const uint8_t* lb = sm + kOffH + (wn * 64 + g) * 64 + t * 16;
    const uint8_t* lr = sm + kOffHs + (wn * 64 + g) * 8;
    const uint32_t sel0 = 0x4400u + (t & 1) * 0x1111u, sel1 = sel0 + 0x2222u;

    float cur[kM16][kN8][4];
    {
        const int b = static_cast<int>(blockIdx.x);
        const uint4 T = job_at(b);
        if (tid == 0) jobs[0] = T;
        if (tid < kUsed / 4) reinterpret_cast<uint32_t*>(sm + kOffUsed)[tid] = p.used[(T.w >> 2) * (kUsed / 4) + tid];
        if (kS2 && tid < kBases / 16) *reinterpret_cast<uint4*>(sm + kOffBase + tid * 16) = *reinterpret_cast<const uint4*>(base_piece(T));
        ask_end(T, 0);
        set_source(T);
    }
#ifndef _WIN32
    reinterpret_cast<uint32_t*>(sm + kOffHere)[tid] = sb + kOffH + tid * 16;
#endif
    __syncthreads();   // the barriers are set up, the bases there
    sfor<3>([&](auto ii) { copies(ii, 0, 0); });
    if (lane == 0) bar_arrive(left + 24);   // slot 3 is free
    for (int j = 0;; ++j) {   // the j-th job of this CTA
        bool more = false;
        int claimed = 0;   // the next job
        // the warp's pairs: the first one and how many
        auto columns = [&](const uint4& T) {
            return wn ? make_int2(T.z, max(static_cast<int>(T.y - T.z), 0)) : make_int2(0, min(T.y, T.z));
        };
        const int na = (columns(jobs[j & 3]).y + 7) >> 3;   // the warp's n8 tiles
#pragma unroll
        for (int mi = 0; mi < kM16; ++mi)
#pragma unroll
            for (int ni = 0; ni < kN8; ++ni) cur[mi][ni][0] = cur[mi][ni][1] = cur[mi][ni][2] = cur[mi][ni][3] = 0.f;

        auto leave = [&](int slot) {
            __syncwarp();
            if (lane == 0) bar_arrive(left + 8 * slot);
        };
        // At step i of group kg: the slot of the step before gets that step of the next group; in the last one, of the
        // next job
        auto refill = [&](auto ii, int kg, auto last) {
            constexpr int i = decltype(ii)::value, s = (i + 3) & 3;
            constexpr bool LAST = decltype(last)::value;
            if constexpr (LAST && i > 0)
                if (!more) return;
            bar_wait(left + 8 * s, kg & 1);
            if constexpr (!LAST && i == 0) {   // the next job, a group of steps for each of these
                if (kg == kSteps4 - 4 && tid == 0) claimed = G + atomicAdd(p.next, 1);
                if (kg == kSteps4 - 3 && tid == 0) cp16(sb + kOffClaim, p.qt + claimed / kSlices, claimed < J);
                if (kg == kSteps4 - 2 && tid == 0) {
                    jobs[(j + 1) & 3] = claimed < J ? job_of(*reinterpret_cast<const uint4*>(sm + kOffClaim), claimed) : make_uint4(0u, 0u, 0u, 0u);
                    bar_arrive(next);
                }
            }
            if constexpr (!LAST && i == 2) {
                if (kg == kSteps4 - 2) {
                    bar_wait(next, j & 1);
                    more = jobs[(j + 1) & 3].y != 0;
                    if (more) ask(jobs[(j + 1) & 3], j + 1);
                }
            }
            if constexpr (LAST && i == 1) {
                const uint4 T = jobs[(j + 1) & 3];
                set_source(T);
                ask_end(T, j + 1);
            }
            copies(std::integral_constant<int, s>{}, i == 0 ? kg : LAST ? 0 : kg + 1, (LAST && i > 0 ? j + 1 : j) & 1);
        };
        // The K loop of NN n8 tiles
        auto run = [&](auto nn) {
            constexpr int NN = decltype(nn)::value;
            uint32_t A[kM16][4], A2[kM16][4], S[kM16], S2[kM16];   // this step's operands and those of the next one
            uint4 B[NN], B2;
            uint2 Q[NN], Q2;
            // Step i of group kg: 8 units' code words of 8 outputs each, turned into the outputs' words of 8 units each
            auto load_a = [&](int i, int kg, uint32_t (&a)[kM16][4], uint32_t (&s)[kM16]) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t x[8], r[8];
#pragma unroll
                    for (int c = 0; c < 8; ++c) x[c] = *reinterpret_cast<const uint32_t*>(la + i * kSlot + (32 * h + c) * (kBM / 2));
                    transpose8(x, r);
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) a[mi][2 * h] = r[2 * mi], a[mi][2 * h + 1] = r[2 * mi + 1];
                }
                uint2 e[2];
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const uint2 v = *reinterpret_cast<const uint2*>(ls + i * kSlot + b * kBM);
                    e[b] = v;
                    if constexpr (kS2) {
                        const uint2 c = *reinterpret_cast<const uint2*>(lt + (j & 1) * kBases + (2 * i + b) * kBM);
                        const bool esc = (c.x & 0xFFu) == 0xFFu;
                        const uint32_t d = ((kg & 2) ? v.y : v.x) >> (16 * (kg & 1));
                        auto word = [&](uint32_t bases, uint32_t st) {   // byte k: 2^(base + step - 15) as E4M3
                            const uint32_t f = bases + ((st & 0x303u) | ((st << 14) & 0x3030000u));
                            return kern::ptx::f16x2_to_e4m3x2(__byte_perm(f, 0, 0x4140) << 10) |
                                   (kern::ptx::f16x2_to_e4m3x2(__byte_perm(f, 0, 0x4342) << 10) << 16);
                        };
                        const uint32_t e0 = word(c.x, d), e1 = word(c.y, d >> 4);
                        e[b].x = esc ? v.x : e0, e[b].y = esc ? v.y : e1;
                    }
                }
                s[0] = __byte_perm(e[0].x, e[1].x, sel0), s[1] = __byte_perm(e[0].x, e[1].x, sel1);
                s[2] = __byte_perm(e[0].y, e[1].y, sel0), s[3] = __byte_perm(e[0].y, e[1].y, sel1);
            };
            auto load_b = [&](int ni, int i, uint4& b, uint2& q) {   // both terms' codes and scales
                b = *reinterpret_cast<const uint4*>(lb + i * kSlot + ni * 512);
                q = *reinterpret_cast<const uint2*>(lr + i * kSlot + ni * 64);
            };
            // Step i of group kg. Behind the loads of an operand stand the 8 products of the n8 tile before it
            auto step = [&](auto ii, int kg, auto last, auto more_steps) {
                constexpr int i = decltype(ii)::value, n = (i + 1) & 3;
                constexpr bool NEXT = decltype(more_steps)::value;
                sfor<NN>([&](auto kk) {
                    constexpr int ni = decltype(kk)::value;
                    if constexpr (ni + 1 < NN) {
                        load_b(ni + 1, i, B[ni + 1], Q[ni + 1]);
                        if constexpr (ni + 2 == NN) leave(i);
                    } else if constexpr (NEXT) {
                        const int k2 = i == 3 ? kg + 1 : kg;
                        bar_wait(full + 8 * n, k2 & 1);
                        load_a(n, k2, A2, S2), load_b(0, n, B2, Q2);
                        if constexpr (NN == 1) leave(n);
                    }
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) mma_fp4(cur[mi][ni], A[mi], B[ni].x, B[ni].y, S[mi], Q[ni].x);
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) mma_fp4(cur[mi][ni], A[mi], B[ni].z, B[ni].w, S[mi], Q[ni].y);
                    if constexpr (ni == (NN > 1 ? 1 : 0)) refill(ii, kg, last);
                });
                if constexpr (NEXT) {
                    B[0] = B2, Q[0] = Q2;
#pragma unroll
                    for (int mi = 0; mi < kM16; ++mi) {
                        S[mi] = S2[mi];
#pragma unroll
                        for (int q = 0; q < 4; ++q) A[mi][q] = A2[mi][q];
                    }
                }
            };
            load_a(0, 0, A, S), load_b(0, 0, B[0], Q[0]);
            if constexpr (NN == 1) leave(0);
#pragma unroll 1
            for (int kg = 0; kg < kSteps4 - 1; ++kg) sfor<4>([&](auto ii) { step(ii, kg, no, yes); });
            sfor<3>([&](auto ii) { step(ii, kSteps4 - 1, yes, yes); });
            step(std::integral_constant<int, 3>{}, kSteps4 - 1, yes, no);
        };
        bar_wait(full, 0);
        if (na > 0) {
            sfor<kN8>([&](auto k) {
                if (na == decltype(k)::value + 1) run(std::integral_constant<int, decltype(k)::value + 1>{});
            });
        } else {   // no pair of its own: the warp's part of the copies
            auto idle = [&](int kg, auto last) {
                sfor<4>([&](auto ii) {
                    constexpr int i = decltype(ii)::value;
                    if (kg + i > 0) bar_wait(full + 8 * i, kg & 1);
                    leave(i);
                    refill(ii, kg, last);
                });
            };
#pragma unroll 1
            for (int kg = 0; kg < kSteps4 - 1; ++kg) idle(kg, no);
            idle(kSteps4 - 1, yes);
        }

        // The outputs of NE n8 tiles: straight-line code, so half of them where the job has no more. x -> 2 half (1/2 + x w /
        // (2 half step)), rounded to a whole number by the sum with 1.5 2^23: the low 16 bits of that float are the number. A
        // lane holds two words of 4 outputs. It gives one of them to the lane with the same rows of the neighbour group of 16
        // outputs for one of that group's: so an addition of the warp fills whole sectors of 32 bytes, and the cache takes them in
        // half the time.
        auto store = [&](auto ne) {
            constexpr int NE = decltype(ne)::value;
            const int tid = tid_anew();
            const int lane = tid & 31, g = lane >> 2, t = lane & 3, wm = (tid >> 5) % kWarpsM;
            const uint4 T = jobs[j & 3];
            const int2 mine = columns(T);
            const int c0 = mine.x + 2 * t, cend = mine.x + mine.y;
            const float sc = __fmul_rn(*reinterpret_cast<const float*>(sm + kOffScale2 + (j & 1) * 4), kA4UnitH);
            const SumSlot* tw = reinterpret_cast<const SumSlot*>(sm + kOffTw + (j & 1) * (kBN * 8)) + c0;
            const bool odd = (g & 2) != 0;
            uint16_t* o0 = p.slab + kBM * (T.w & 3) + 64 * wm + 8 * (g & ~2) + (odd ? 4 : 0);
#pragma unroll
            for (int ni = 0; ni < NE; ++ni)
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const bool ok = c0 + ni * 8 + q < cend;
                    const SumSlot ts = tw[ni * 8 + q];
                    const float f = __fmul_rn(ts.w, sc), wide = static_cast<float>(ts.row >> 16);
                    uint16_t* o = o0 + static_cast<size_t>(ok ? ts.row & 0xffffu : 0u) * kLatent;
                    auto word = [&](float x) { return __float_as_uint(__fmaf_rn(fma_sat(x, f, 0.5f), wide, 12582912.f)); };
                    uint32_t lo[2], hi[2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {   // outputs 4 h .. 4 h + 3 of the lane's 8
                        lo[h] = __byte_perm(word(cur[2 * h][ni][q]), word(cur[2 * h][ni][q + 2]), 0x5410);
                        hi[h] = __byte_perm(word(cur[2 * h + 1][ni][q]), word(cur[2 * h + 1][ni][q + 2]), 0x5410);
                    }
                    const uint32_t l = __shfl_xor_sync(0xffffffffu, odd ? lo[0] : lo[1], 8);
                    const uint32_t h = __shfl_xor_sync(0xffffffffu, odd ? hi[0] : hi[1], 8);
                    // group g & ~2: its own first word, or (odd) its second one from the partner; then group g | 2
                    add64_if(o, odd ? l : lo[0], odd ? h : hi[0], keep, ok);
                    add64_if(o + 16, odd ? lo[1] : l, odd ? hi[1] : h, keep, ok);
                }
        };
        if (na > kN8 / 2) store(std::integral_constant<int, kN8>{});
        else if (na > 0) store(std::integral_constant<int, kN8 / 2>{});
        if (!more) break;
    }
}

size_t a256(size_t v) { return (v + 255) & ~size_t{255}; }

}  // namespace

namespace {
template <class F>
MoeSum lay_out(int rows, F&& take) {
    const size_t R = static_cast<size_t>(rows), P = R * kExpertsPerToken;
    MoeSum m{};
    m.slab = reinterpret_cast<uint16_t*>(take(R * kLatent * 2));
    m.step = reinterpret_cast<SumStep*>(take(R * sizeof(SumStep)));
    m.tw = reinterpret_cast<SumSlot*>(take(P * sizeof(SumSlot)));
    m.pairs = take(P * sizeof(PairSize));
    m.next = reinterpret_cast<int*>(take(4));
    return m;
}
}  // namespace

size_t moe_sum_bytes(int rows) {
    size_t n = 0;
    lay_out(rows, [&](size_t b) -> uint8_t* { return n += a256(b), nullptr; });
    return n;
}

MoeSum moe_sum(void* base, int rows) {
    uint8_t* p = static_cast<uint8_t*>(base);
    return lay_out(rows, [&](size_t b) { return std::exchange(p, p + a256(b)); });
}

cudaError_t experts_w2_lengths(const ExpertSet& e, int n, float* len, cudaStream_t s) {
    w2_length_kernel<<<n, kLane, 0, s>>>(e, len);
    return cudaGetLastError();
}

cudaError_t experts_w2_sum(const ExpertSet& e, const MoeGroup& g, const float* wts, int n, const uint8_t* hq, const MoeSum& m, cudaStream_t s) {
    if (n <= 0) return cudaSuccess;
    if (!e.w2len) return cudaErrorInvalidValue;
    const int P = n * kExpertsPerToken, n16 = n * (kLatent / 8);
    cudaError_t r;
    go(sum_sizes_kernel, std::min(2 * kSMs, (n16 + 255) / 256), 256, 0, s, reinterpret_cast<int4*>(m.slab), n16, g, wts, e.w2len, P, m);
    if ((r = cudaGetLastError()) != cudaSuccess) return r;
    go(sum_steps_kernel, (n + 255) / 256, 256, 0, s, wts, n, m);
    if ((r = cudaGetLastError()) != cudaSuccess) return r;
    const SumArgs a{e.codes, e.scales, e.esc, e.ctab, e.scale2, g.qtw, g.nqw, m.next, hq, m.tw, m.slab, g.used};
    auto products = [&](auto s2) {
        auto* const k = sum_w2_kernel<decltype(s2)::value>;
        static const cudaError_t fits = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, ring::kBytes);
        if (fits != cudaSuccess) return fits;
        return go(k, kSMs, ring::kThreads, ring::kBytes, s, a);
    };
    return e.s2 ? products(std::true_type{}) : products(std::false_type{});
}

}  // namespace fp4::nano::k
