// moe_sparse.cu - option moe_sparse (moe_sparse.h): the unit-major w2 layout made at load and its products.
// Decode reads only the hidden units an item's pairs use: an item is (column tile, chain of 32-unit blocks), its CTA
// walks the set bits of the pairs' non-zero mask, one 4-byte code word per unit and thread, and the 8 chains meet in a
// fixed tree. Prompt chunks run dense f16 tensor-core tiles straight from the unit-major codes (on A4 h: moe_sum.cu).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>

#include "kern/prod/ctalog.cuh"
#include "kern/prod/place.cuh"
#include "kern/prod/ptx.cuh"
#include "load/fragment.h"
#include "nano/dims.h"
#include "nano/moe_prompt.h"
#include "nano/moe_sparse.h"
#include "nano/moe_sparse.cuh"
#include "nano/pdl.cuh"

namespace fp4::nano::k {

namespace {

using namespace sparse;

// ------------------------------------------------------------------------------------------------ layout (load)

__global__ void __launch_bounds__(256) units_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ codes,
                                                    uint8_t* __restrict__ scales, int e0, uint8_t* const* ctab) {
    const int i = blockIdx.y;
    const uint8_t* sc = src + static_cast<size_t>(i) * (kExpertMatCodes + kExpertMatScales);
    const uint8_t* ss = sc + kExpertMatCodes;
    uint8_t* dc = (ctab ? ctab[e0 + i] : codes + static_cast<size_t>(e0 + i) * kExpertCodes) + kExpertMatCodes;
    uint8_t* ds = scales ? scales + static_cast<size_t>(e0 + i) * kExpertScales + kExpertMatScales : nullptr;
    constexpr uint32_t K = kExpertHidden;
    for (uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < kExpertMatCodes; d += gridDim.x * blockDim.x) {
        const uint32_t j = d / kUnitBytes, rb = d % kUnitBytes, cb = j >> 1;
        uint32_t out = 0;
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t r = 2 * rb + h;
            const uint8_t byte = sc[load::frag_code_word(r, cb & ~3u, K) + (cb & 3u)];
            const uint32_t nib = (j & 1) ? byte >> 4 : byte & 15u;
            out |= nib << (4 * h);
        }
        dc[d] = static_cast<uint8_t>(out);
    }
    if (!scales) return;   // expert_s2: the scales are in their own form already
    for (uint32_t d = blockIdx.x * blockDim.x + threadIdx.x; d < static_cast<uint32_t>(kUnitScales); d += gridDim.x * blockDim.x) {
        const uint32_t b = d / kLatent, r = d % kLatent;
        ds[d] = ss[load::frag_scale_byte(r, 2 * b, K)];
    }
}

// experts_host: the experts' w2 codes from wherever the table says into the scratch (cudaMemcpy2D needs one stride).
__global__ void __launch_bounds__(256) w2_gather_kernel(uint8_t* const* __restrict__ ctab, int e0, uint8_t* __restrict__ dst) {
    const uint4* s = reinterpret_cast<const uint4*>(ctab[e0 + blockIdx.y] + kExpertMatCodes);
    uint4* d = reinterpret_cast<uint4*>(dst + static_cast<size_t>(blockIdx.y) * (kExpertMatCodes + kExpertMatScales));
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < kExpertMatCodes / 16; i += gridDim.x * blockDim.x) d[i] = s[i];
}

// One warp per (expert, 32-unit word): unit k's 384 code bytes as 96 words, 3 per lane, then a vote per unit.
__global__ void __launch_bounds__(256) alive_kernel(const uint8_t* __restrict__ codes, uint32_t* __restrict__ alive, int n,
                                                    const uint8_t* const* ctab) {
    const int lane = threadIdx.x & 31;
    const size_t w = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (w >= static_cast<size_t>(n) * kExpertAliveWords) return;
    const size_t e = w / kExpertAliveWords, b = w % kExpertAliveWords;
    const uint32_t* u = reinterpret_cast<const uint32_t*>(expert_codes(codes, ctab, static_cast<int>(e)) + kExpertMatCodes + 32 * b * kUnitBytes);
    uint32_t bits = 0;
    for (int k = 0; k < 32; ++k, u += kUnitBytes / 4) {
        const uint32_t v = (__ldg(u + lane) | __ldg(u + lane + 32) | __ldg(u + lane + 64)) & 0x77777777u;   // magnitudes
        bits |= (__any_sync(0xffffffffu, v != 0) ? 1u : 0u) << k;
    }
    if (lane == 0) alive[w] = bits;
}

// ------------------------------------------------------------------------------------------------ product

struct SparseArgs {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const ExpertTile* qt;
    const int* nq;
    const int32_t* spair;
    const uint16_t* h;
    void* y;   // decode: f32 parts [pair][8][768] (times scale2); prompt: bf16 [pair][768]
    const uint8_t* esc = nullptr;   // expert_s2: the escape table (scales then holds the 2-bit form)
    const uint8_t* const* ctab = nullptr;   // ExpertSet::ctab (experts_host)
};


// Decode: an item is (column tile q, chain c), a CTA of 96 threads; the chain's 16 scale blocks (12 KB) go to shared
// memory once per item; parts[pair][c][768] = scale2 x the chain's sum. kS2 (expert_s2): each thread's scales of the
// chain in registers (sparse::S2Thread) instead, the same values.
template <bool kS2>
__global__ void __launch_bounds__(kLane, 6) sparse_dec_kernel(SparseArgs a) {
    FP4_CTA_MARK(1);
    pdl_begin();
    FP4_CTA_WAITED();
    __shared__ __align__(16) uint16_t sh[kDecNP][kChainUnits];
    __shared__ __align__(16) uint8_t ssc[kS2 ? 16 : kChainBlocks * kLatent];
    __shared__ uint32_t mask[kChainBlocks];
    const int li = threadIdx.x, o0 = 8 * li;
    const int items = *a.nq * kGroups;
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int q = item / kGroups, c = item - q * kGroups;
        const ExpertTile t = a.qt[q];
        const int ncols = min(t.nend - t.n0, kGroupCols);
        const uint8_t* wc = expert_codes(a.codes, a.ctab, t.e) + kExpertMatCodes;
        const uint8_t* ws = a.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales;
        const float s2 = a.scale2[2 * t.e + 1];
        S2Thread st{};
        if constexpr (kS2) {
            st = s2_load(a.scales + static_cast<size_t>(t.e) * kExpertS2 + kS2W1, a.esc, c, li);
        } else {
            __syncthreads();   // the previous item is done with ssc
            for (int x = li; x < kChainBlocks * kLatent / 16; x += kLane) {   // 768 pieces of 16 bytes, 8 per thread
                const int i = x / (kLatent / 16), r = x - i * (kLatent / 16);
                reinterpret_cast<uint4*>(ssc)[x] = __ldg(reinterpret_cast<const uint4*>(ws + static_cast<size_t>(c + kGroups * i) * kLatent) + r);
            }
        }
        for (int c0 = 0; c0 < ncols; c0 += kDecNP) {
            const int np = min(kDecNP, ncols - c0);
            __syncthreads();   // sh and mask are free, ssc is written
            load_h<kDecNP>(a.h, t.base + t.n0 + c0, np, c, li, sh, mask);
            __syncthreads();
            float acc[kDecNP][8] = {};
            chain<kDecNP, true, kS2>(wc, ws, ssc, mask, sh, c, o0, np, acc, &st);
            for (int p = 0; p < np; ++p) {
                float* o = static_cast<float*>(a.y) + (static_cast<size_t>(a.spair[t.base + t.n0 + c0 + p]) * kGroups + c) * kLatent + o0;
                float4 v0, v1;
                v0.x = acc[p][0] * s2, v0.y = acc[p][1] * s2, v0.z = acc[p][2] * s2, v0.w = acc[p][3] * s2;
                v1.x = acc[p][4] * s2, v1.y = acc[p][5] * s2, v1.z = acc[p][6] * s2, v1.w = acc[p][7] * s2;
                reinterpret_cast<float4*>(o)[0] = v0;
                reinterpret_cast<float4*>(o)[1] = v1;
            }
        }
    }
}

// fy[pair][r] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)) of the parts.
__global__ void __launch_bounds__(256) parts_kernel(const float* __restrict__ parts, float* __restrict__ y, int npairs) {
    FP4_CTA_MARK(2);
    pdl_begin();
    FP4_CTA_WAITED();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= npairs * kLatent) return;
    const int p = i / kLatent, r = i - p * kLatent;
    const float* s = parts + static_cast<size_t>(p) * kGroups * kLatent + r;
    float g[kGroups];
#pragma unroll
    for (int k = 0; k < kGroups; ++k) g[k] = s[k * kLatent];
    y[i] = ((g[0] + g[1]) + (g[2] + g[3])) + ((g[4] + g[5]) + (g[6] + g[7]));
}

// Prompt: dense tensor-core tiles over the unit-major layout (a chunk's column tiles use most units, so skipping
// zeros does not pay there). An item is (column tile, slice of 256 outputs), a CTA of 8 warps, 32 outputs each; K steps
// of 32 units (one scale block): h [32 pairs][32] f16, the slice's codes [32 units][128 bytes] and its 256 scales by
// cp.async into 4 stages. The B fragments come straight from the codes: lane group g of warp w holds outputs
// w 32 + 4 g .. + 3 (one 16-bit word per unit), output w 32 + 4 g + j as column g of n-tile j; e2m1 x e4m3 is exact
// in f16. y = bf16(sum x scale2) by pair through shared memory.
// kS2 (expert_s2): the stage's scales are written by threads from the 2-bit form (s2w_load two steps ahead, an escape
// entry's bytes one step ahead, the conversion and a shared store one step before the stage is computed), so its products
// skip the conversion; still 0-4 % slower than the E4M3 form. An escape read at the store itself would stall its warp
// and with it the CTA's next barrier.
// One thread's word of a stage's scales: outputs 4 h .. 4 h + 3 of thread x of the 2-bit form (chain c, li) at
// chain block i.
struct S2Word {
    uint2 b;      // the 8 bases (or the escape mark and index)
    uint32_t wd;  // the step word of blocks i & ~1 and i | 1
    uint32_t ev;  // an escape's 4 E4M3 bytes (s2w_resolve)
};
__device__ __forceinline__ S2Word s2w_load(const uint8_t* w2s2, int x, int i) {
    return {__ldg(reinterpret_cast<const uint2*>(w2s2) + x), __ldg(reinterpret_cast<const uint32_t*>(w2s2 + kS2W2Bases + 32 * x + 4 * (i >> 1))), 0u};
}
__device__ __forceinline__ void s2w_resolve(S2Word& w, const uint8_t* esc, int i, int h) {
    if ((w.b.x & 0xFFu) == 0xFFu) w.ev = __ldg(reinterpret_cast<const uint32_t*>(esc + static_cast<size_t>(w.b.y) * kS2EscBytes + 8 * i + 4 * h));
}
// Its 4 scales as f16 (x: outputs 4 h, 4 h + 1; y: the next two): 2^(E - 15 + step), or the escape entry's.
__device__ __forceinline__ uint2 s2w_f16(const S2Word& w, int i, int h) {
    if ((w.b.x & 0xFFu) == 0xFFu) return make_uint2(kern::ptx::e4m3x2_to_f16x2(w.ev), kern::ptx::e4m3x2_to_f16x2(w.ev >> 16));
    // output 4h + j's step at bits 0, 8, 2, 10 (j = 0..3) of d: to byte j
    const uint32_t d = w.wd >> (16 * (i & 1) + 4 * h);
    const uint32_t r = (h ? w.b.y : w.b.x) + ((d & 0x303u) | ((d << 14) & 0x3030000u));   // byte j: E + step (at most 26)
    return make_uint2(__byte_perm(r, 0, 0x4140) << 10, __byte_perm(r, 0, 0x4342) << 10);
}
constexpr int kMN = 256;
constexpr int kMSlices = kLatent / kMN;          // 3
constexpr int kMThreads = 256;
constexpr int kMStages = 4;
constexpr int kAPitch = 80;                      // bytes per h row: 32 f16 + 16 (no bank conflicts in ldmatrix)
constexpr int kCPitch = kMN / 2 + 16;            // 144 bytes per unit row
constexpr int kStageA = 32 * kAPitch;            // 2,560
constexpr int kStageC = 32 * kCPitch;            // 4,608
constexpr int kStage = kStageA + kStageC + kMN;  // 7,424
template <bool kS2>
constexpr int kStageT = kStage + (kS2 ? kMN : 0);   // kS2: the scales as f16
constexpr int kOutPitch = kMN + 8;               // bf16 per output row in the epilogue
static_assert(32 * kOutPitch * 2 <= kMStages * kStage);

__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

// B fragments of 4 n-tiles for K pair (unit a, unit b): low half the lower unit.
__device__ __forceinline__ void bpair(uint32_t a, uint32_t b, const uint32_t (&sc)[4], uint32_t (&o)[4]) {
    const uint32_t c02 = (a & 0x0F0Fu) | ((b << 4) & 0xF0F0u);   // bytes: outputs 0, 2
    const uint32_t c13 = ((a >> 4) & 0x0F0Fu) | (b & 0xF0F0u);   // outputs 1, 3
    o[0] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c02), sc[0]);
    o[1] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c13), sc[1]);
    o[2] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c02 >> 8), sc[2]);
    o[3] = kern::ptx::hmul2(kern::ptx::e2m1x2_to_f16x2(c13 >> 8), sc[3]);
}

template <bool kS2>
__global__ void __launch_bounds__(kMThreads) units_mma_kernel(SparseArgs a) {
    constexpr int kSt = kStageT<kS2>;
    __shared__ __align__(16) uint8_t sm[kMStages * kSt];
    const int q = blockIdx.x / kMSlices, sl = blockIdx.x - q * kMSlices;
    if (q >= *a.nq) return;
    const ExpertTile t = a.qt[q];
    const int ncols = min(t.nend - t.n0, kGroupCols);
    const uint8_t* wc = expert_codes(a.codes, a.ctab, t.e) + kExpertMatCodes + sl * (kMN / 2);
    const uint8_t* ws = kS2 ? nullptr : a.scales + static_cast<size_t>(t.e) * kExpertScales + kExpertMatScales + sl * kMN;
    const uint8_t* w2s2 = kS2 ? a.scales + static_cast<size_t>(t.e) * kExpertS2 + kS2W1 : nullptr;
    const float s2 = a.scale2[2 * t.e + 1];
    const int tid = threadIdx.x;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    // copies of one stage: codes piece tid (unit tid / 8), h piece tid (row tid / 4) for tid < 128, scales tid < 16
    const int cu = tid >> 3, cpc = tid & 7, hr = (tid >> 2) & 31, hpc = tid & 3;
    const uint8_t* csrc = wc + static_cast<size_t>(cu) * kUnitBytes + 16 * cpc;
    const uint8_t* hsrc = reinterpret_cast<const uint8_t*>(a.h + static_cast<size_t>(t.base + t.n0 + min(hr, ncols - 1)) * kExpertHidden) + 16 * hpc;
    const bool hok = hr < ncols;
    auto issue = [&](int ks, int st) {
        const uint32_t b = sbase + st * kSt;
        cp16(b + kStageA + cu * kCPitch + 16 * cpc, csrc + static_cast<size_t>(ks) * 32 * kUnitBytes, true);
        if (tid < 128) cp16(b + hr * kAPitch + 16 * hpc, hsrc + 64 * ks, hok);
        if (!kS2 && tid < 16) cp16(b + kStageA + kStageC + 16 * tid, ws + static_cast<size_t>(ks) * kLatent + 16 * tid, true);
    };
    const int w = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    // kS2: thread tid < 64 writes the stage's scale word tid (outputs 4 tid .. + 3 of the slice: li tid / 2, half tid % 2)
    // of block ks = chain ks % 8's block ks / 8, loaded two steps before (one step's compute is too short for a load)
    const int sx = kLane / kMSlices * sl + (tid >> 1), sh = tid & 1;
    S2Word sw{}, sw2{};   // steps ks + 1 (escape resolved), ks + 2
    auto s2_put = [&](int ks) {   // f16: 8 bytes per thread
        *reinterpret_cast<uint2*>(sm + (ks % kMStages) * kSt + kStageA + kStageC + 8 * tid) = s2w_f16(sw, ks >> 3, sh);
    };
    if (kS2 && tid < 64) {
        sw = s2w_load(w2s2, sx, 0);
        s2w_resolve(sw, a.esc, 0, sh);
        s2_put(0);
        sw = s2w_load(w2s2, kLane + sx, 0);
        s2w_resolve(sw, a.esc, 0, sh);
        sw2 = s2w_load(w2s2, 2 * kLane + sx, 0);
    }
#pragma unroll
    for (int st = 0; st < kMStages - 1; ++st) {
        issue(st, st);
        cp_commit();
    }
    const bool two = ncols > 16;
    float acc[2][4][4] = {};
    constexpr int kSteps = kExpertHidden / 32;
    for (int ks = 0; ks < kSteps; ++ks) {
        cp_wait<kMStages - 2>();
        __syncthreads();
        if (ks + kMStages - 1 < kSteps) issue(ks + kMStages - 1, (ks + kMStages - 1) % kMStages);
        cp_commit();
        if (kS2 && tid < 64 && ks + 1 < kSteps) {   // step ks + 1's scales (its stage is free: step ks - 3 was computed)
            s2_put(ks + 1);
            if (ks + 2 < kSteps) {
                sw = sw2;
                s2w_resolve(sw, a.esc, (ks + 2) >> 3, sh);
            }
            if (ks + 3 < kSteps) sw2 = s2w_load(w2s2, kLane * ((ks + 3) & 7) + sx, (ks + 3) >> 3);
        }
        const uint8_t* p = sm + (ks % kMStages) * kSt;
        const uint32_t ps = sbase + (ks % kMStages) * kSt;
        uint32_t d01, d23;
        if constexpr (kS2) {
            const uint2 f = *reinterpret_cast<const uint2*>(p + kStageA + kStageC + 64 * w + 8 * g);
            d01 = f.x, d23 = f.y;
        } else {
            const uint32_t s4 = *reinterpret_cast<const uint32_t*>(p + kStageA + kStageC + 32 * w + 4 * g);
            d01 = kern::ptx::e4m3x2_to_f16x2(s4), d23 = kern::ptx::e4m3x2_to_f16x2(s4 >> 16);
        }
        const uint32_t sc[4] = {__byte_perm(d01, 0, 0x1010), __byte_perm(d01, 0, 0x3232), __byte_perm(d23, 0, 0x1010), __byte_perm(d23, 0, 0x3232)};
        const uint8_t* cb = p + kStageA + 16 * w + 2 * g;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k0 = 16 * kh + 2 * tq;
            const uint32_t u0 = *reinterpret_cast<const uint16_t*>(cb + k0 * kCPitch);
            const uint32_t u1 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 1) * kCPitch);
            const uint32_t u8 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 8) * kCPitch);
            const uint32_t u9 = *reinterpret_cast<const uint16_t*>(cb + (k0 + 9) * kCPitch);
            uint32_t b0[4], b1[4];
            bpair(u0, u1, sc, b0);
            bpair(u8, u9, sc, b1);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if (mt == 1 && !two) break;
                uint32_t af[4];
                const uint32_t ad = ps + (16 * mt + (lane & 15)) * kAPitch + (16 * kh + 8 * (lane >> 4)) * 2;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                             : "r"(ad));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t bf[2] = {b0[j], b1[j]};
                    kern::ptx::mma_f16(acc[mt][j], af, bf);
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    auto* out = reinterpret_cast<__nv_bfloat16*>(sm);   // [32][kOutPitch]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const int m = 16 * mt + g + 8 * (x >> 1), col = 32 * w + 4 * (2 * tq + (x & 1)) + j;
                out[m * kOutPitch + col] = __float2bfloat16_rn(acc[mt][j][x] * s2);
            }
    __syncthreads();
    for (int i = tid; i < ncols * (kMN / 8); i += kMThreads) {
        const int m = i / (kMN / 8), pc = i - m * (kMN / 8);
        const uint4 v = *reinterpret_cast<const uint4*>(out + m * kOutPitch + 8 * pc);
        *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(a.y) + static_cast<size_t>(a.spair[t.base + t.n0 + m]) * kLatent + sl * kMN + 8 * pc) = v;
    }
}

// Decode, form 1 (the default): an item is (slot q, chain c), one pair per CTA, so an expert that several rows chose
// spreads over several CTAs at once (their common scale and code lines meet in L2) instead of one CTA walking its pairs
// 4 at a time. The slot's expert, pair and h load together (h is by slot, so its address needs no table); the thread's
// own scale bytes go to shared memory by cp.async and are waited for only after the first code words are in flight;
// the non-zero units become an ascending list; the sums take f16 weights and FHFMA (chain_h16). The same bits per
// pair as sparse_dec_kernel.
struct Dec1Args {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* scale2;
    const int32_t* sexp;
    const int32_t* spair;
    const uint16_t* h;
    float* parts;
    int items;   // 8 x pairs
    const uint8_t* esc = nullptr;   // expert_s2: the escape table (scales then holds the 2-bit form)
    const uint8_t* const* ctab = nullptr;   // ExpertSet::ctab (experts_host)
};

// kS2 (expert_s2): the thread's scales of the chain by sparse::s2_load into registers where the form without the
// option issues its cp.async (both are waited for only at the first block), no scale bytes in shared memory.
template <bool kS2>
__global__ void __launch_bounds__(kLane, 6) sparse_dec1_kernel(Dec1Args a) {
    FP4_CTA_MARK(1);
    pdl_begin();
    FP4_CTA_WAITED();
    __shared__ __align__(16) uint16_t sh[kChainUnits];
    __shared__ __align__(16) uint8_t ssc[kS2 ? 16 : kChainBlocks * kLatent];   // thread li's bytes: block i at i 768 + 8 li
    __shared__ uint32_t mask[kChainBlocks];
    __shared__ uint16_t list[kChainUnits];
    const int li = threadIdx.x, o0 = 8 * li;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(ssc)) + o0;
    for (int item = blockIdx.x; item < a.items; item += gridDim.x) {
        const int q = item / kGroups, c = item - q * kGroups;
        const int e = __ldg(a.sexp + q), pair = __ldg(a.spair + q);
        const float s2 = __ldg(a.scale2 + 2 * e + 1);
        const int i = li >> 2, quarter = li & 3;   // h: 64 threads, 8 units of chain block i each
        uint4 v{};
        if (li < 64) v = *reinterpret_cast<const uint4*>(a.h + static_cast<size_t>(q) * kExpertHidden + 32 * (c + kGroups * i) + 8 * quarter);
        S2Thread st{};
        if constexpr (kS2) {
            st = s2_load(a.scales + static_cast<size_t>(e) * kExpertS2 + kS2W1, a.esc, c, li);
        } else {
            const uint8_t* ws = a.scales + static_cast<size_t>(e) * kExpertScales + kExpertMatScales + static_cast<size_t>(c) * kLatent + o0;
#pragma unroll
            for (int b = 0; b < kChainBlocks; ++b)
                asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(sbase + b * kLatent), "l"(ws + static_cast<size_t>(b) * kGroups * kLatent) : "memory");
            cp_commit();
        }
        __syncthreads();   // the previous item is done with sh, mask and list
        if (li < 64) {
            *reinterpret_cast<uint4*>(&sh[32 * i + 8 * quarter]) = v;
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t bits = 0;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                bits |= ((w[x] & 0x7fffu) ? 1u : 0u) << (2 * x);
                bits |= ((w[x] & 0x7fff0000u) ? 1u : 0u) << (2 * x + 1);
            }
            bits <<= 8 * quarter;
            bits |= __shfl_xor_sync(0xffffffffu, bits, 1);   // the 4 lanes of a block are neighbours in one warp
            bits |= __shfl_xor_sync(0xffffffffu, bits, 2);
            if (quarter == 0) mask[i] = bits;
        }
        __syncthreads();
        const int n = compact_global(mask, list, li, c);
        __syncthreads();
        float acc[8] = {};
        chain_h16<kS2>(expert_codes(a.codes, a.ctab, e) + kExpertMatCodes, ssc, list, n, sh, o0, acc, &st);
        float* o = a.parts + (static_cast<size_t>(pair) * kGroups + c) * kLatent + o0;
        reinterpret_cast<float4*>(o)[0] = make_float4(acc[0] * s2, acc[1] * s2, acc[2] * s2, acc[3] * s2);
        reinterpret_cast<float4*>(o)[1] = make_float4(acc[4] * s2, acc[5] * s2, acc[6] * s2, acc[7] * s2);
    }
}

constexpr int kSMs = 48;

int g_form = -1;   // experts_w2_set_form
int form_now() {
    static const int env = [] {
        const char* v = std::getenv("NANO5_W2DEC");
        return v && *v ? std::atoi(v) : 1;
    }();
    return g_form >= 0 ? g_form : env;
}

template <class K>
int per_sm(K kernel) {
    int v = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kernel, kLane, 0) != cudaSuccess || v < 1) v = 1;
    return v;
}

}  // namespace

void experts_w2_set_form(int f) { g_form = f; }
int experts_w2_form() { return form_now(); }

cudaError_t experts_alive_mask(const uint8_t* codes, int n, uint32_t* alive, cudaStream_t s, const uint8_t* const* ctab) {
    if (n <= 0) return cudaSuccess;
    const size_t warps = static_cast<size_t>(n) * kExpertAliveWords;
    alive_kernel<<<static_cast<unsigned>((warps + 7) / 8), 256, 0, s>>>(codes, alive, n, ctab);
    return cudaGetLastError();
}

cudaError_t experts_w2_to_units(uint8_t* codes, uint8_t* scales, int n, uint8_t* scratch, int batch, cudaStream_t s, uint8_t* const* ctab) {
    if (ctab && scales) return cudaErrorInvalidValue;   // the table form is expert_s2's: codes only
    const size_t pitch = kExpertMatCodes + kExpertMatScales;
    for (int e0 = 0; e0 < n; e0 += batch) {
        const int nb = std::min(batch, n - e0);
        cudaError_t e = cudaSuccess;
        if (ctab) {
            w2_gather_kernel<<<dim3(64, static_cast<unsigned>(nb)), 256, 0, s>>>(ctab, e0, scratch);
            e = cudaGetLastError();
        } else {
            e = cudaMemcpy2DAsync(scratch, pitch, codes + static_cast<size_t>(e0) * kExpertCodes + kExpertMatCodes, kExpertCodes,
                                  kExpertMatCodes, static_cast<size_t>(nb), cudaMemcpyDeviceToDevice, s);
        }
        if (e == cudaSuccess && scales)
            e = cudaMemcpy2DAsync(scratch + kExpertMatCodes, pitch, scales + static_cast<size_t>(e0) * kExpertScales + kExpertMatScales,
                                  kExpertScales, kExpertMatScales, static_cast<size_t>(nb), cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) return e;
        units_kernel<<<dim3(64, static_cast<unsigned>(nb)), 256, 0, s>>>(scratch, codes, scales, e0, ctab);
        if ((e = cudaGetLastError()) != cudaSuccess) return e;
    }
    return cudaSuccess;
}

namespace {

template <bool kS2>
cudaError_t sparse_parts(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* parts, cudaStream_t s) {
    if (form_now() == 0) {   // the grouping's column tiles are at most npairs
        const SparseArgs a{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, h, parts, e.esc, e.ctab};
        static const int per = per_sm(sparse_dec_kernel<kS2>);
        const int grid = std::min(npairs * kGroups, 2 * kSMs * per);
        go(sparse_dec_kernel<kS2>, grid, kLane, kern::place::smem(sparse_dec_kernel<kS2>, grid, kLane, 0, kern::place::sparse(), s), s, a);
        return cudaGetLastError();
    }
    const Dec1Args a{e.codes, e.scales, e.scale2, g.sexp, g.spair, h, parts, npairs * kGroups, e.esc, e.ctab};
    static const int per = per_sm(sparse_dec1_kernel<kS2>);
    const int grid = std::min(a.items, 2 * kSMs * per);
    go(sparse_dec1_kernel<kS2>, grid, kLane, kern::place::smem(sparse_dec1_kernel<kS2>, grid, kLane, 0, kern::place::sparse(), s), s, a);
    return cudaGetLastError();
}

}  // namespace

cudaError_t experts_w2_sparse_parts(const ExpertSet& e, const MoeGroup& g, int npairs, const uint16_t* h, float* parts, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    return e.s2 ? sparse_parts<true>(e, g, npairs, h, parts, s) : sparse_parts<false>(e, g, npairs, h, parts, s);
}

void experts_w2_place_warm() {
    kern::place::warm(sparse_dec_kernel<false>, kLane, 0, kern::place::sparse());
    kern::place::warm(sparse_dec1_kernel<false>, kLane, 0, kern::place::sparse());
    kern::place::warm(sparse_dec_kernel<true>, kLane, 0, kern::place::sparse());
    kern::place::warm(sparse_dec1_kernel<true>, kLane, 0, kern::place::sparse());
    kern::place::warm(parts_kernel, 256, 0, kern::place::sparse());
}

cudaError_t experts_w2_parts_sum(const float* parts, float* y, int npairs, cudaStream_t s) {
    if (npairs <= 0) return cudaSuccess;
    const int grid = (npairs * kLatent + 255) / 256;
    go(parts_kernel, grid, 256, kern::place::smem(parts_kernel, grid, 256, 0, kern::place::sparse(), s), s, parts, y, npairs);
    return cudaGetLastError();
}

cudaError_t experts_w2_units16(const ExpertSet& e, const MoeGroup& g, int max_tiles, const uint16_t* h, uint16_t* y16, cudaStream_t s) {
    if (max_tiles <= 0) return cudaSuccess;
    const SparseArgs a{e.codes, e.scales, e.scale2, g.qt, g.nq, g.spair, h, y16, e.esc, e.ctab};
    if (e.s2) units_mma_kernel<true><<<max_tiles * kMSlices, kMThreads, 0, s>>>(a);
    else units_mma_kernel<false><<<max_tiles * kMSlices, kMThreads, 0, s>>>(a);
    return cudaGetLastError();
}

}  // namespace fp4::nano::k

namespace fp4::ctalog {
FP4_CTALOG_SETTER(set_sparse, kSparse)
}  // namespace fp4::ctalog
