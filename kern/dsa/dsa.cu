// dsa.cu - the DSA kernels of dsa.h: append (K, V, indexer key, indexer query into caches and scratch), index scores on
// FP8 tensor cores (mma m16n8k32 e4m3), exact top-2048 (radix select, ties to the lower position; the prompt's in
// pick.cuh), attention over the selection on BF16 tensor cores in fixed 64-key groups, the group merge.
#include "kern/dsa/dsa.h"
#include "kern/dsa/sample.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "kern/prod/a4p.cuh"
#include "kern/prod/q8g.cuh"

namespace fp4::dsa {
namespace {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr float kAttScale = 0.0625f;                  // 256^-0.5
constexpr float kIdxWScale = 0.044194173824159216f;   // 128^-0.5 * 4^-0.5
constexpr float kIdxEps = 1e-6f;

// ---------------------------------------------------------------- small device helpers

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ uint16_t bf16_bits(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float bf16_val(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float bf16_round(float x) { return bf16_val(bf16_bits(x)); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    return (uint32_t)bf16_bits(lo) | ((uint32_t)bf16_bits(hi) << 16);
}

// An input value as the reference uses it: the projection output rounded to bf16 (exact for bf16 input).
__device__ __forceinline__ float load_in(const void* p, Fmt f, size_t i) {
    return f == Fmt::f32 ? bf16_round(static_cast<const float*>(p)[i]) : bf16_val(static_cast<const uint16_t*>(p)[i]);
}
// Two adjacent input values (i even) as a bf16x2 register, lower index in the low half.
__device__ __forceinline__ uint32_t load_in2(const void* p, Fmt f, size_t i) {
    if (f == Fmt::f32) {
        const float2 v = *reinterpret_cast<const float2*>(static_cast<const float*>(p) + i);
        return pack_bf16(v.x, v.y);
    }
    return *reinterpret_cast<const uint32_t*>(static_cast<const uint16_t*>(p) + i);
}

// The checkpoint's scale rule 2^ceil(log2(amax / 448)) from the f32 quotient as the reference
// computes it. amax > 0 and amax / 448 a normal number.
__device__ __forceinline__ float pow2_scale(float amax) {
    const float r = amax / 448.0f;
    const uint32_t u = __float_as_uint(r);
    if ((u & 0x7FFFFFu) == 0) return r;
    return __uint_as_float(((u >> 23) + 1u) << 23);
}
// e4m3 code of x (RN, ties to even, saturating at +-448: the reference's clamp then cast).
__device__ __forceinline__ uint32_t e4m3_code(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return r & 0xFFu;
}
// Two e4m3 codes (low byte = lower index) times a power-of-two scale, exactly, as a bf16x2 register.
__device__ __forceinline__ uint32_t e4m3x2_bf16x2(uint32_t c2, float s) {
    uint32_t h;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"((uint16_t)c2));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    return pack_bf16(f.x * s, f.y * s);
}
// 16 e4m3 codes (one 16-byte piece of a cached K or V, one scale) to 8 bf16x2 registers, the bits of e4m3x2_bf16x2,
// whose 8 instructions per pair would be about half the fp8 kernel's work. A code's 7 magnitude
// bits placed at bf16 bits 10..4 (its sign at 15) read as a bf16 of the code's value x 2^-120: normal codes get the
// exponent field e (2^(e-127) instead of 2^(e-7)), subnormal codes a bf16 subnormal of the same mantissa (m 2^-129
// instead of m 2^-9). One bf16 multiply by 2^120 s then gives the value; for s = 2^-117 .. 2^7 every product is a bf16
// normal with at most 4 significant bits, so neither form rounds and both give the same bits (signed zeros too). Other
// scales and pieces holding a NaN code (0x7F / 0xFF: append writes one only for a NaN input) take e4m3x2_bf16x2.
// Per pair: a byte permute with sign fill, a shift, a mask, a bf16x2 multiply.
__device__ __forceinline__ bool e4m3x16_fast_ok(const uint4 w, float s) {
    const uint32_t u = __float_as_uint(s);
    const uint32_t nan = ((w.x & 0x7F7F7F7Fu) + 0x01010101u) | ((w.y & 0x7F7F7F7Fu) + 0x01010101u) |
                         ((w.z & 0x7F7F7F7Fu) + 0x01010101u) | ((w.w & 0x7F7F7F7Fu) + 0x01010101u);
    return (u & 0x807FFFFFu) == 0 && u - (10u << 23) <= (124u << 23) && !(nan & 0x80808080u);
}
__device__ __forceinline__ void e4m3x16_fast(const uint4 w, float s, uint32_t (&o)[8]) {
    const uint32_t u = __float_as_uint(s), m16 = (u + (120u << 23)) >> 16, m = m16 | (m16 << 16);   // bf16x2 2^120 s
    const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bytes [sign fill of c1, c1, sign fill of c0, c0] and the same of c3, c2 (prmt's sign-replicate selector bit;
        // __byte_perm keeps only 3 bits of each selector nibble)
        uint32_t b[2];
        asm("prmt.b32 %0, %1, 0, 0x9180;" : "=r"(b[0]) : "r"(wd[i]));
        asm("prmt.b32 %0, %1, 0, 0xB3A2;" : "=r"(b[1]) : "r"(wd[i]));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t v = (b[h] << 4) & 0x87F087F0u;
            asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(o[2 * i + h]) : "r"(v), "r"(m));
        }
    }
}
__device__ __forceinline__ void e4m3x16_slow(const uint4 w, float s, uint32_t (&o)[8]) {
    const uint32_t wd[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        o[2 * i] = e4m3x2_bf16x2(wd[i] & 0xFFFFu, s);
        o[2 * i + 1] = e4m3x2_bf16x2(wd[i] >> 16, s);
    }
}
__device__ __forceinline__ void e4m3x16_bf16(const uint4 w, float s, uint32_t (&o)[8]) {
    if (e4m3x16_fast_ok(w, s)) e4m3x16_fast(w, s, o);
    else e4m3x16_slow(w, s, o);
}

// Order key of a score: larger score, larger key; -0 and +0 are one key.
__device__ __forceinline__ uint32_t order_key(float x) {
    uint32_t u = __float_as_uint(x);
    if (x == 0.0f) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// The float whose order key is k (k from a finite float, or with its low bits cleared): x >= key_float(k) exactly when
// order_key(x) >= k.
__device__ __forceinline__ float key_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}
// Key of a candidate in a total order: score first, then the lower position.
__device__ __forceinline__ uint64_t cand_key(uint32_t okey, int32_t pos) {
    return ((uint64_t)okey << 32) | (uint32_t)~pos;
}

// A load the compiler may not sink into the branch that uses it (the score loop issues two rounds ahead).
__device__ __forceinline__ float ldg_nc4(const float* p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// 32 rows of 16 bytes (lane l gives row l's address), transposed, as B operands of two m16n8k32 products: lane 4 g + t gets
// rows 4 t .. 4 t + 3 of columns g (r0) and g + 8 (r1), rows 16 + 4 t .. of the same columns in r2 and r3.
__device__ __forceinline__ void ldsm_t8(uint32_t (&r)[4], const void* p) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
// Four values as e4m3 codes (RN, saturating), v0 in the lowest byte.
__device__ __forceinline__ uint32_t e4m3x4(float v0, float v1, float v2, float v3) {
    uint32_t r;
    asm("{ .reg .b16 a, b;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 a, %2, %1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 b, %4, %3;\n\t"
        "mov.b32 %0, {a, b}; }"
        : "=r"(r) : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return r;
}
__device__ __forceinline__ float ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_e4m3(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(kFull, v, o));
    return v;
}

// ---------------------------------------------------------------- append

// One CTA of 256 threads per row: thread i owns K[i], V[i]; warps 0-3 the indexer query heads 0-3 (rows that select),
// warp 4 the indexer key (lane: dims 4 lane .. 4 lane + 3).
__global__ void __launch_bounds__(256) append_kernel(const Layer L, const Row* rows) {
    __shared__ float amax_s[8][2];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = rows[r];
    if (row.pos < 0) return;
    const size_t slot = (size_t)row.base + (size_t)row.pos;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    const float kx = load_in(L.k, L.in, (size_t)r * L.ld_k + tid);
    const float vx = load_in(L.v, L.in, (size_t)r * L.ld_v + tid);
    if (L.kv_fmt == KvFmt::bf16) {
        uint16_t* kv = reinterpret_cast<uint16_t*>(L.kv + slot * kKvRow16);
        kv[tid] = bf16_bits(kx);
        kv[kDim + tid] = bf16_bits(vx);
    } else {
        // Blocks of 128 values: K0 = warps 0-3, K1 = warps 4-7 (and V alike), power-of-two scale per block.
        const float ak = warp_max(fabsf(kx)), av = warp_max(fabsf(vx));
        if (lane == 0) amax_s[warp][0] = ak, amax_s[warp][1] = av;
        __syncthreads();
        const int b0 = warp & 4;
        const float mk = fmaxf(fmaxf(amax_s[b0][0], amax_s[b0 + 1][0]), fmaxf(amax_s[b0 + 2][0], amax_s[b0 + 3][0]));
        const float mv = fmaxf(fmaxf(amax_s[b0][1], amax_s[b0 + 1][1]), fmaxf(amax_s[b0 + 2][1], amax_s[b0 + 3][1]));
        const float sk = mk > 0.0f ? pow2_scale(mk) : 1.0f, sv = mv > 0.0f ? pow2_scale(mv) : 1.0f;
        uint8_t* kv = L.kv + slot * kKvRow8;
        kv[tid] = (uint8_t)e4m3_code(kx / sk);
        kv[kDim + tid] = (uint8_t)e4m3_code(vx / sv);
        if ((tid & 127) == 0) {
            float* sc = reinterpret_cast<float*>(kv + 2 * kDim);
            sc[tid >> 7] = sk;
            sc[2 + (tid >> 7)] = sv;
        }
    }

    if (warp == 4) {
        // Indexer key: bf16(wk x) -> LayerNorm (FP32, eps 1e-6, weight and bias) -> bf16 -> e4m3 with
        // one power-of-two scale per token.
        float x[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) x[e] = load_in(L.ik, L.in, (size_t)r * L.ld_ik + 4 * lane + e);
        const float mu = warp_sum((x[0] + x[1]) + (x[2] + x[3])) * (1.0f / kIdxDim);
        float d[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) d[e] = x[e] - mu;
        const float var = warp_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / kIdxDim);
        const float rstd = 1.0f / sqrtf(var + kIdxEps);
        float y[4];
        float am = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int i = 4 * lane + e;
            y[e] = bf16_round(d[e] * rstd * bf16_val(L.k_norm_w[i]) + bf16_val(L.k_norm_b[i]));
            am = fmaxf(am, fabsf(y[e]));
        }
        am = warp_max(am);
        const float s = pow2_scale(fmaxf(am, 1e-10f));
        uint32_t w = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) w |= e4m3_code(y[e] / s) << (8 * e);
        *reinterpret_cast<uint32_t*>(L.ikc + slot * kIdxRow + 4 * lane) = w;
        if (lane == 0) L.iks[slot] = s;
    } else if (warp < kIdxHeads && row.pos >= kTopK && L.iq) {
        // Indexer query head `warp`: bf16(wq_b xq) -> e4m3 with a power-of-two scale
        // per (token, head); the scale goes into the head weight, exact since ReLU commutes with a positive scale.
        float x[4];
        float am = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            x[e] = load_in(L.iq, L.in, (size_t)r * L.ld_iq + warp * kIdxDim + 4 * lane + e);
            am = fmaxf(am, fabsf(x[e]));
        }
        am = warp_max(am);
        const float s = pow2_scale(fmaxf(am, 1e-10f));
        uint32_t w = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) w |= e4m3_code(x[e] / s) << (8 * e);
        *reinterpret_cast<uint32_t*>(L.sc.iq + (size_t)r * kIq + warp * kIdxDim + 4 * lane) = w;
        if (lane == 0) {
            const float wi = load_in(L.iw, L.in, (size_t)r * L.ld_iw + warp);
            L.sc.iw[(size_t)r * kIdxHeads + warp] = wi * kIdxWScale * s;
        }
    }
}

// ---------------------------------------------------------------- scores

struct ScoreArgs {
    const Row* rows;
    const uint8_t* ikc;
    const float* iks;
    const uint8_t* iq;
    const float* iw;
    float* scores;
    int ld;
    uint32_t* hist;
};

// mbarrier and bulk copy (TMA, 1D) helpers for the score kernel's key streams.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    uint32_t ok = 0;
    while (!ok)
        asm volatile(
            "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
            : "=r"(ok)
            : "r"(smem_u32(bar)), "r"(parity)
            : "memory");
}
// One thread: bytes (multiple of 16, both addresses 16-byte aligned) from global to shared, completion on bar.
// The destination is this CTA's shared memory (.shared::cta, PTX 8.6): with .shared::cluster ptxas adds a branch per
// copy to a driver routine for a remote CTA (__cuda_syscall_cp_async_bulk_unicast), whose stack makes the driver raise
// every thread's stack limit the first time a score kernel runs (a context past 2,048 tokens).
__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
}

constexpr int kScoreWarps = 8;
constexpr int kRoundKeys = 32;   // keys per stream round: four 8-key mma tiles
struct ScoreSmem {
    uint8_t kb[kScoreWarps][2][kRoundKeys * kIdxRow];   // per stream (a warp) two stages of 32 indexer keys (4 KB each)
    uint64_t bar[kScoreWarps][2];
    uint32_t hs[kHistBins];
};

// I(t, s) = s_k * sum_h w'[h] relu(qc_h . kc(s)), heads summed in order (w'[0] relu_0 first, then fma per head), on FP8
// tensor cores (mma m16n8k32 e4m3, the 128 dims in 4 k-steps in a fixed order). Dim map: a lane (g = lane / 4, t = lane %
// 4) reads bytes 32 t .. 32 t + 31 of a key or query (one 32-byte load serves all four k-steps); words 2 s, 2 s + 1 of it
// are its registers for k-step s, i.e. mma column 4 t + i of k-step s is dim 32 t + 8 s + i and column 16 + 4 t + i is dim
// 32 t + 8 s + 4 + i.
// Decode, row x: CTA y takes the 256-key blocks y, y + ny, ..: about one CTA per SM. 16 keys are A, the row's 4 heads B
// (columns 4..7 empty), the top-12-bit histogram of the scores fused; eight key streams of one warp. The prompt's pass
// (pick.cuh) has the queries as A: the same products in the same k order and the same epilogue operations, so a score has
// the same bits in both (an mma entry does not depend on which operand holds which vector; the tests check that). Keys
// arrive by bulk copy (TMA): each stream's rounds pass through two 4 KB stages with an mbarrier each.
__global__ void __launch_bounds__(kScoreWarps * 32, 1) score_kernel(const ScoreArgs a) {
    extern __shared__ __align__(128) uint8_t smraw[];
    ScoreSmem& S = *reinterpret_cast<ScoreSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    constexpr int BK = kScoreWarps * kRoundKeys;
    const int tid = threadIdx.x, lane = tid & 31, st = tid >> 5, g = lane >> 2, t = lane & 3, r = blockIdx.x;
    const Row row = a.rows[r];
    const int kend = row.pos + 1;
    if (row.pos < kTopK || (int)blockIdx.y * BK >= kend) return;
    // First key of the stream's round i, or -1 past the end.
    auto first = [&](int i) -> int {
        const int kt = ((int)blockIdx.y + i * (int)gridDim.y) * BK + st * kRoundKeys;
        return kt < kend ? kt : -1;
    };
    uint64_t* bar = S.bar[st];
    if (lane == 0) {
        mbar_init(&bar[0]), mbar_init(&bar[1]);
        mbar_init_fence();
    }
    __syncwarp();
    auto issue = [&](int kt, int sg) {
        if (lane == 0)
            bulk_load(S.kb[st][sg], a.ikc + ((size_t)row.base + (size_t)kt) * kIdxRow,
                      (uint32_t)min(kRoundKeys, kend - kt) * (uint32_t)kIdxRow, &bar[sg]);
    };
    auto scales = [&](int kt, float (&sk)[2][2]) {   // of keys 16 m + g + 8 e
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                sk[m][e] = ldg_nc4(a.iks + (size_t)row.base + (size_t)min(kt + 16 * m + g + 8 * e, kend - 1));
    };
    float skc[2][2], skn[2][2];   // key scales of the current and the next round (loaded one round ahead)
    int ktc = first(0);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int kt = i ? first(i) : ktc;
        if (kt >= 0) issue(kt, i);
    }
    if (ktc >= 0) scales(ktc, skc);
    // The B operand, column g = query head g (g < 4; zero columns 4..7), words 2 s, 2 s + 1 of bytes 32 t .. 32 t + 31 for
    // k-step s; the lane's heads 2 (t & 1), + 1 for the head sum.
    uint4 bq[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
    if (g < kIdxHeads) {
        const uint4* qp = reinterpret_cast<const uint4*>(a.iq + (size_t)r * kIq + g * kIdxDim + 32 * t);
        bq[0] = qp[0], bq[1] = qp[1];
    }
    const float dw0 = a.iw[(size_t)r * kIdxHeads + 2 * (t & 1)], dw1 = a.iw[(size_t)r * kIdxHeads + 2 * (t & 1) + 1];
    for (int i = tid; i < kHistBins; i += kScoreWarps * 32) S.hs[i] = 0;
    __syncthreads();

    // c[0], c[1] = key g, heads 2 t, 2 t + 1; c[2], c[3] = key g + 8. Lane t = 0 sums heads 0, 1 and lane t = 1 adds heads
    // 2, 3 in the prompt pass's operations (w0 x0, then fma per head, then the key scale).
    float* const out = a.scores + (size_t)r * a.ld;
    auto compute = [&](int kt, const uint8_t* kb, const float (&sk)[2][2]) {
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            uint4 ka[2][2];
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint8_t* kr = kb + (16 * m + g + 8 * hf) * kIdxRow + 32 * t;
                ka[hf][0] = *reinterpret_cast<const uint4*>(kr);
                ka[hf][1] = *reinterpret_cast<const uint4*>(kr + 16);
            }
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            mma_e4m3(c, ka[0][0].x, ka[1][0].x, ka[0][0].y, ka[1][0].y, bq[0].x, bq[0].y);
            mma_e4m3(c, ka[0][0].z, ka[1][0].z, ka[0][0].w, ka[1][0].w, bq[0].z, bq[0].w);
            mma_e4m3(c, ka[0][1].x, ka[1][1].x, ka[0][1].y, ka[1][1].y, bq[1].x, bq[1].y);
            mma_e4m3(c, ka[0][1].z, ka[1][1].z, ka[0][1].w, ka[1][1].w, bq[1].z, bq[1].w);
            const float x0 = fmaxf(c[0], 0.0f), x1 = fmaxf(c[1], 0.0f), x2 = fmaxf(c[2], 0.0f), x3 = fmaxf(c[3], 0.0f);
            const float pa = fmaf(dw1, x1, dw0 * x0), pb = fmaf(dw1, x3, dw0 * x2);
            const float qa0 = __shfl_xor_sync(kFull, pa, 1), qb0 = __shfl_xor_sync(kFull, pb, 1);
            if (t == 1) {
                const float sa = fmaf(dw1, x1, fmaf(dw0, x0, qa0)) * sk[m][0];
                const float sb = fmaf(dw1, x3, fmaf(dw0, x2, qb0)) * sk[m][1];
                const int kA = kt + 16 * m + g, kB = kA + 8;
                if (kA < kend) {
                    out[kA] = sa;
                    atomicAdd(&S.hs[order_key(sa) >> 20], 1u);
                }
                if (kB < kend) {
                    out[kB] = sb;
                    atomicAdd(&S.hs[order_key(sb) >> 20], 1u);
                }
            }
        }
    };
    // Round i uses stage i % 2; a stage's k-th use waits for parity k & 1. Its refill (round i + 2) is issued after the
    // round; the next round's key scales are loaded before it.
    for (int i = 0; ktc >= 0; ++i) {
        const int sg = i & 1;
        const int ktn = first(i + 1);
        if (ktn >= 0) scales(ktn, skn);
        mbar_wait(&bar[sg], (uint32_t)(i >> 1) & 1u);
        compute(ktc, S.kb[st][sg], skc);
        __syncwarp();
        const int ktr = first(i + 2);
        if (ktr >= 0) issue(ktr, sg);
        ktc = ktn;
#pragma unroll
        for (int m = 0; m < 2; ++m) skc[m][0] = skn[m][0], skc[m][1] = skn[m][1];
    }
    __syncthreads();
    uint32_t* gh = a.hist + (size_t)r * kHistBins;
    for (int i = tid; i < kHistBins; i += kScoreWarps * 32)
        if (const uint32_t v = S.hs[i]) atomicAdd(gh + i, v);
}

// ---------------------------------------------------------------- top-2048

constexpr int kSelThreads = 1024;
constexpr int kFiltThreads = 256;
constexpr int kFiltTile = 4096;   // positions per filter step: 256 threads x 4 float4

struct SelSmem {
    uint32_t hist[kHistBins];
    uint32_t h2[1024];
    int32_t list_a[kTopK];
    uint32_t ckey[kCandCap];
    int32_t cpos[kCandCap];
    uint32_t wsum[32];
    uint32_t res[4];
};

struct SelArgs {
    const Row* rows;
    const float* scores;
    int ld;
    uint32_t* hist;
    int32_t* sel;
    uint32_t* stats;
    uint32_t* bitmap;   // decode: filter + cut
    int ldb;
    uint32_t* cand;
    uint32_t* ccount;
    int tiles;          // filter: kFiltTile steps per CTA
};

// Exclusive scan of v over the NTH threads in thread order; total of all. Ends with a barrier (wsum free again).
template <int NTH = kSelThreads>
__device__ uint32_t block_scan(uint32_t v, uint32_t* wsum, uint32_t& total) {
    constexpr int NW = NTH / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(kFull, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = lane < NW ? wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(kFull, w, o);
            if (lane >= o) w += y;
        }
        if (lane < NW) wsum[lane] = w;
    }
    __syncthreads();
    total = wsum[NW - 1];
    const uint32_t before = (warp ? wsum[warp - 1] : 0u) + x - v;
    __syncthreads();
    return before;
}

// h[0 .. NTH PER): res[0] = the bin b with above(b) < need <= above(b) + h[b] (above = count in higher bins),
// res[1] = above(b), res[2] = h[b]. Needs sum(h) >= need >= 1. Thread 0 owns the highest bins.
template <int PER, int NTH = kSelThreads>
__device__ void find_bin(const uint32_t* h, uint32_t need, uint32_t* wsum, uint32_t* res) {
    const int top = NTH * PER - 1 - (int)threadIdx.x * PER;
    uint32_t loc = 0;
#pragma unroll
    for (int e = 0; e < PER; ++e) loc += h[top - e];
    uint32_t total;
    uint32_t above = block_scan<NTH>(loc, wsum, total);
    if (above < need && above + loc >= need) {
#pragma unroll
        for (int e = 0; e < PER; ++e) {
            const uint32_t c = h[top - e];
            if (above + c >= need) {
                res[0] = (uint32_t)(top - e), res[1] = above, res[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
}

// Order keys of scores i0 .. i0 + 3 that exist (bit e of the mask).
__device__ __forceinline__ uint32_t load_keys4(const float* sc, int i0, int n, uint32_t (&k)[4]) {
    if (i0 + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(sc + i0);
        k[0] = order_key(v.x), k[1] = order_key(v.y), k[2] = order_key(v.z), k[3] = order_key(v.w);
        return 15u;
    }
    uint32_t m = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        k[e] = 0;
        if (i0 + e < n) k[e] = order_key(sc[i0 + e]), m |= 1u << e;
    }
    return m;
}

// The top-2048 of a row with pos >= 2048: the positions of the 2048 largest scores among 0..pos, ascending; equal
// scores at the cut go to the lower positions. Steps 1-2 in the callers: histogram of the order keys' top 12 bits, the
// bin `prefix` holding the 2048th key (`need` of the 2048 are in it, `inbin` keys in all). 3. while that bin holds
// more than kCandCap keys, 10 more bits over all scores (at most twice: then the bin is one key value); 4. one ordered
// pass: keys above the bin are selected (list A, ascending), keys in the bin are candidates (shared memory, ascending)
// - or, if the bin is one value, the first `need` of them are selected directly; 5. the candidates' remaining bits in
// shared memory give the exact cut, an ordered compaction keeps the selected candidates; 6. merge of the two ascending
// lists. Positions come out in order because every pass compacts by a block scan in position order.
__device__ void select_rest(SelSmem& S, const SelArgs& a, int r, int n, uint32_t prefix, uint32_t need,
                            uint32_t inbin) {
    const int tid = threadIdx.x;
    const float* sc = a.scores + (size_t)r * a.ld;
    int32_t* out = a.sel + (size_t)r * kTopK;
    const uint32_t first_bin = inbin;
    int pbits = 12;
    bool refined = false;
    while (inbin > (uint32_t)kCandCap && pbits < 32) {
        refined = true;
        const int shift = 32 - pbits - 10;
        S.h2[tid] = 0;
        __syncthreads();
        for (int i0 = 4 * tid; i0 < n; i0 += 4 * kSelThreads) {
            uint32_t k[4];
            const uint32_t m = load_keys4(sc, i0, n, k);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if ((m >> e & 1) && (k[e] >> (32 - pbits)) == prefix) atomicAdd(&S.h2[(k[e] >> shift) & 1023u], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, need, S.wsum, S.res);
        prefix = (prefix << 10) | S.res[0], need -= S.res[1], inbin = S.res[2];
        pbits += 10;
    }
    if (tid == 0 && a.stats) {
        atomicAdd(&a.stats[0], 1u);
        if (refined) atomicAdd(&a.stats[1], 1u);
        if (pbits == 32) atomicAdd(&a.stats[2], 1u);
        atomicMax(&a.stats[3], first_bin);
    }

    const bool exact = pbits == 32;
    const int pshift = 32 - pbits;
    uint32_t nd = 0, nc = 0;
    for (int t0 = 0; t0 < n; t0 += 4 * kSelThreads) {
        const int i0 = t0 + 4 * tid;
        uint32_t k[4];
        const uint32_t m = load_keys4(sc, i0, n, k);
        uint32_t dm = 0, cm = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (!(m >> e & 1)) continue;
            const uint32_t kp = k[e] >> pshift;
            if (kp > prefix) dm |= 1u << e;
            else if (kp == prefix) cm |= 1u << e;
        }
        uint32_t tot;
        const uint32_t before = block_scan((uint32_t)__popc(dm) | ((uint32_t)__popc(cm) << 16), S.wsum, tot);
        uint32_t d = nd + (before & 0xFFFFu), c = nc + (before >> 16);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (dm >> e & 1) {
                if (exact) out[d + min(c, need)] = i0 + e;
                else S.list_a[d] = i0 + e;
                ++d;
            } else if (cm >> e & 1) {
                if (exact) {
                    if (c < need) out[d + c] = i0 + e;
                } else {
                    S.ckey[c] = k[e], S.cpos[c] = i0 + e;
                }
                ++c;
            }
        }
        nd += tot & 0xFFFFu, nc += tot >> 16;
    }
    if (exact) return;

    __syncthreads();
    // The cut among the candidates (all share the top pbits bits).
    uint32_t cut = prefix, left = need;
    for (int pb = pbits; pb < 32; pb += 10) {
        const int shift = 32 - pb - 10;
        S.h2[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < nc; i += kSelThreads) {
            const uint32_t k = S.ckey[i];
            if ((k >> (32 - pb)) == cut) atomicAdd(&S.h2[(k >> shift) & 1023u], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, left, S.wsum, S.res);
        cut = (cut << 10) | S.res[0], left -= S.res[1];
    }
    // Keep candidates above the cut and the first `left` equal to it, in order, in place (an output index is never
    // above its input index, and a tile is read before it is written).
    uint32_t ng = 0, nt = 0;
    for (uint32_t c0 = 0; c0 < nc; c0 += kSelThreads) {
        const uint32_t i = c0 + tid;
        uint32_t k = 0;
        int p = 0;
        if (i < nc) k = S.ckey[i], p = S.cpos[i];
        const bool gt = i < nc && k > cut, tie = i < nc && k == cut;
        uint32_t tot;
        const uint32_t before = block_scan((uint32_t)gt | ((uint32_t)tie << 16), S.wsum, tot);
        const uint32_t gb = ng + (before & 0xFFFFu), tb = nt + (before >> 16);
        if (gt) S.cpos[gb + min(tb, left)] = p;
        else if (tie && tb < left) S.cpos[gb + tb] = p;
        ng += tot & 0xFFFFu, nt += tot >> 16;
        __syncthreads();
    }
    // Merge list A (kTopK - need, ascending) with the kept candidates (need, ascending).
    const uint32_t na = kTopK - need, nb = need;
    for (uint32_t i = tid; i < na; i += kSelThreads) {
        const int p = S.list_a[i];
        uint32_t lo = 0, hi = nb;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (S.cpos[mid] < p) lo = mid + 1;
            else hi = mid;
        }
        out[i + lo] = p;
    }
    for (uint32_t j = tid; j < nb; j += kSelThreads) {
        const int p = S.cpos[j];
        uint32_t lo = 0, hi = na;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (S.list_a[mid] < p) lo = mid + 1;
            else hi = mid;
        }
        out[j + lo] = p;
    }
}

// Decode, step 1 of 2, many CTAs per row: the bin of the 2048th key from the score kernel's histogram (every CTA the
// same), then per position: above the bin -> its bit in the row's bitmap (every word of 0..pos rewritten each launch),
// in the bin -> (order key, position) appended to the row's candidate list (any order; one atomic per CTA step).
__global__ void __launch_bounds__(kFiltThreads) filter_kernel(const SelArgs a) {
    __shared__ uint32_t h[kHistBins];
    __shared__ uint32_t wsum[32];
    __shared__ uint32_t res[4];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < kTopK) return;
    const int n = row.pos + 1;
    const int p0 = blockIdx.y * a.tiles * kFiltTile;
    if (p0 >= n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    {
        const uint4* gh = reinterpret_cast<const uint4*>(a.hist + (size_t)r * kHistBins);
#pragma unroll
        for (int e = 0; e < kHistBins / 4 / kFiltThreads; ++e)
            reinterpret_cast<uint4*>(h)[tid + kFiltThreads * e] = __ldcg(gh + tid + kFiltThreads * e);
    }
    __syncthreads();
    find_bin<kHistBins / kFiltThreads, kFiltThreads>(h, kTopK, wsum, res);
    const uint32_t bin = res[0];
    const float* sc = a.scores + (size_t)r * a.ld;
    uint32_t* bm = a.bitmap + (size_t)r * a.ldb;
    uint2* cand = reinterpret_cast<uint2*>(a.cand) + (size_t)r * kCandCap;
    const int p1 = min(p0 + a.tiles * kFiltTile, n);
    for (int t0 = p0; t0 < p1; t0 += kFiltTile) {
        // Thread: positions t0 + 1024 e + 4 tid .. +3; lanes 8 j .. 8 j + 7 of a warp make one 32-bit word.
        uint32_t k[4][4], m[4], cm[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) m[e] = load_keys4(sc, t0 + 1024 * e + 4 * tid, n, k[e]);
        uint32_t cnt = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            uint32_t dm = 0;
            cm[e] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t kp = k[e][j] >> 20;
                if (m[e] >> j & 1) {
                    if (kp > bin) dm |= 1u << j;
                    else if (kp == bin) cm[e] |= 1u << j;
                }
            }
            cnt += __popc(cm[e]);
            uint32_t w = dm << (4 * (lane & 7));
            w |= __shfl_xor_sync(kFull, w, 1);
            w |= __shfl_xor_sync(kFull, w, 2);
            w |= __shfl_xor_sync(kFull, w, 4);
            const int pw = t0 + 1024 * e + 128 * warp + 32 * (lane >> 3);
            if ((lane & 7) == 0 && pw < n) bm[pw >> 5] = w;
        }
        uint32_t tot;
        const uint32_t before = block_scan<kFiltThreads>(cnt, wsum, tot);
        if (tot) {
            if (tid == 0) res[3] = atomicAdd(a.ccount + r, tot);
            __syncthreads();
            uint32_t idx = res[3] + before;
#pragma unroll
            for (int e = 0; e < 4; ++e)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (cm[e] >> j & 1) {
                        if (idx < (uint32_t)kCandCap)
                            cand[idx] = make_uint2(k[e][j], (uint32_t)(t0 + 1024 * e + 4 * tid + j));
                        ++idx;
                    }
        }
    }
}

// Decode, step 2 of 2, one CTA per row: the histogram again (and zeroed for the next launch), the candidates into
// shared memory, their cut in the total order (score, lower position) by 10-bit radix passes until the bin holds
// exactly the keys still needed, the selected candidates' bits into the bitmap, the ascending list from the bitmap.
// More than kCandCap candidates (scores bunched on one bin): select_rest over all scores instead.
__global__ void __launch_bounds__(kSelThreads, 1) cut_kernel(const SelArgs a) {
    extern __shared__ __align__(16) uint8_t smraw[];
    SelSmem& S = *reinterpret_cast<SelSmem*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < kTopK) return;
    const int n = row.pos + 1;
    const int tid = threadIdx.x;
    {
        uint32_t* gh = a.hist + (size_t)r * kHistBins;
        for (int i = tid; i < kHistBins; i += kSelThreads) S.hist[i] = __ldcg(gh + i), gh[i] = 0;
    }
    __syncthreads();
    find_bin<4>(S.hist, kTopK, S.wsum, S.res);
    const uint32_t prefix = S.res[0], need = kTopK - S.res[1], inbin = S.res[2];
    if (tid == 0) a.ccount[r] = 0;   // == inbin; read by nobody else
    if (inbin > (uint32_t)kCandCap) {
        select_rest(S, a, r, n, prefix, need, inbin);
        return;
    }
    const uint2* cg = reinterpret_cast<const uint2*>(a.cand) + (size_t)r * kCandCap;
    for (uint32_t i = tid; i < inbin; i += kSelThreads) {
        const uint2 v = __ldcg(cg + i);
        S.ckey[i] = v.x, S.cpos[i] = (int32_t)v.y;
    }
    __syncthreads();
    uint64_t cut = prefix;
    int pb = 12;
    uint32_t left = need, cnt = inbin;
    while (cnt > left) {   // keys are unique in this order, so it ends by pb = 64
        const int w = min(10, 64 - pb), shift = 64 - pb - w;
        S.h2[tid] = 0;
        __syncthreads();
        for (uint32_t i = tid; i < inbin; i += kSelThreads) {
            const uint64_t k = cand_key(S.ckey[i], S.cpos[i]);
            if ((k >> (64 - pb)) == cut) atomicAdd(&S.h2[(uint32_t)(k >> shift) & ((1u << w) - 1u)], 1u);
        }
        __syncthreads();
        find_bin<1>(S.h2, left, S.wsum, S.res);
        cut = (cut << w) | S.res[0], left -= S.res[1], cnt = S.res[2];
        pb += w;
    }
    if (tid == 0 && a.stats) {
        atomicAdd(&a.stats[0], 1u);
        if (pb > 32) atomicAdd(&a.stats[2], 1u);   // the cut fell between equal scores
        atomicMax(&a.stats[3], inbin);
    }
    uint32_t* bm = a.bitmap + (size_t)r * a.ldb;
    for (uint32_t i = tid; i < inbin; i += kSelThreads) {
        const int32_t p = S.cpos[i];
        if ((cand_key(S.ckey[i], p) >> (64 - pb)) >= cut) atomicOr(bm + (p >> 5), 1u << (p & 31));
    }
    __syncthreads();
    const int nw = (n + 31) >> 5, per = (nw + kSelThreads - 1) / kSelThreads;
    const int w0 = min(tid * per, nw), w1 = min(w0 + per, nw);
    uint32_t c = 0;
    for (int w = w0; w < w1; ++w) c += __popc(__ldcg(bm + w));
    uint32_t tot;
    uint32_t o = block_scan(c, S.wsum, tot);
    int32_t* out = a.sel + (size_t)r * kTopK;
    for (int w = w0; w < w1; ++w) {
        uint32_t b = __ldcg(bm + w);
        while (b) {
            out[o++] = 32 * w + __ffs(b) - 1;
            b &= b - 1;
        }
    }
}

// ---------------------------------------------------------------- the prompt's selection
#include "kern/dsa/pick.cuh"

// ---------------------------------------------------------------- attention

constexpr int kChunk = 32;        // keys per pipeline step; a group is two chunks
constexpr int kAttThreads = 128;
constexpr int kPStride = 40;      // bf16 per P row (80 B: conflict-free ldmatrix)

// NST stages of K and V (32 keys x 512 B each, 16-byte piece c of key j at [j][c ^ (j & 7)]): 2 for the split form
// (decode: one group per CTA, both chunks' loads in flight at once), 1 for the per-row form (45 KB: two CTAs per SM
// hide each other's load waits; two stages and one CTA per SM are about 30 % slower).
template <int NST>
struct AttSmem {
    uint4 K[NST][kChunk][32];
    uint4 V[NST][kChunk][32];
    float S[kHeads][kChunk];
    uint16_t Ph[kHeads][kPStride];
    uint16_t Pl[kHeads][kPStride];
    float alpha[kHeads];
    float mg[kHeads];
    float lg[kHeads];
    int32_t lst[kTopK];           // the CTA's part of the row's selection (a global read per chunk would stall every issue)
};

struct AttArgs {
    const Row* rows;
    int nrows;
    const void* q;
    int ld_q;
    Fmt in;
    const uint8_t* kv;
    const int32_t* sel;
    float* part;
    float* out;
    int ld_out;
    uint16_t* out16;
    int ld_out16;
    int8_t* q8;
    int ld_q8;
    float* xs8;
    uint8_t* a4;
    int ld_a4;
    float* a4u;
};

// Merge of a group state (mg, lg) into the running state (M, L): the factors for the old and the new O. The same
// function in the split merge kernel and in the per-row kernel, so both give the same bits.
__device__ __forceinline__ void merge_state(float& M, float& L, float mg, float lg, float& fa, float& fb) {
    const float mn = fmaxf(M, mg);
    fa = expf(M - mn);
    fb = expf(mg - mn);
    L = fmaf(lg, fb, L * fa);
    M = mn;
}

__device__ __forceinline__ void store_out(const AttArgs& a, int r, int i, float v0, float v1) {
    if (a.out16) *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + i) = pack_bf16(v0, v1);
    else if (a.out) *reinterpret_cast<float2*>(a.out + (size_t)r * a.ld_out + i) = make_float2(v0, v1);
}

// A row's outputs beside bf16(o), for the 64-dim step k of heads g and g + 8 (a warp's lanes 4 g .. 4 g + 3): w[head][j]
// holds the bf16 values of dims 64 k + 8 j + 2 t and + 1.
//
// The A4 rows (a4p.cuh: kern/prod's pass's bytes), u the row's unit. Lanes 4 g .. 4 g + 3 hold the pairs t of 16-value
// block b (j = 2 b + half), so a block's amax is a reduction over 4 lanes, and transpose4 turns the lanes' code bytes
// into words.
__device__ __forceinline__ void store_a4(const AttArgs& a, int r, int k, const uint32_t (&w)[2][8], float u) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint8_t* const qr = a.a4 + (size_t)r * a.ld_a4;
    // Both heads at once (independent work for 4 warps a CTA). A block's step is computed once, by lane t for
    // block t (a division and a reciprocal: the epilogue's dearest operations), and shared over the 4 lanes.
    float x[2][2][8];   // [head][half][2 b + e]: value 16 b + 8 half + 2 t + e of the head's step
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint32_t v = w[hh][2 * b + hf];
                x[hh][hf][2 * b] = bf16_val((uint16_t)(v & 0xffffu)), x[hh][hf][2 * b + 1] = bf16_val((uint16_t)(v >> 16));
            }
    uint32_t c[2][2][2], kb[2][2];   // code words [head][term][half] (byte b: block b's pair t); block t's scale byte
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            float lm[4];
#pragma unroll
            for (int b = 0; b < 4; ++b)
                lm[b] = fmaxf(fmaxf(fabsf(x[hh][0][2 * b]), fabsf(x[hh][0][2 * b + 1])),
                              fmaxf(fabsf(x[hh][1][2 * b]), fabsf(x[hh][1][2 * b + 1])));
            const float qt = kern::a4p::step(kern::a4p::max4_scatter(lm), u, kb[hh][tm]);
            const float it = __frcp_rn(qt);
            float q[4], inv[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) q[b] = __shfl_sync(kFull, qt, b, 4), inv[b] = __shfl_sync(kFull, it, b, 4);
            c[hh][tm][0] = kern::a4p::codes4(x[hh][0], q, inv);
            c[hh][tm][1] = kern::a4p::codes4(x[hh][1], q, inv);
        }
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int step = 4 * (g + 8 * hh) + k;
        // lane t: the words of block t (bytes from lanes 4 g .. 4 g + 3) where a4.cuh puts them (half hf at
        // 16 (2 (t & 1) + hf) + 4 (t >> 1) of the step's 64 code bytes, term 1 at + 8), and its scale bytes
        uint8_t* const sp = qr + step * 64 + 16 * (2 * (t & 1)) + 4 * (t >> 1);
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
                *reinterpret_cast<uint32_t*>(sp + 16 * hf + 8 * tm) = kern::a4p::transpose4(c[hh][tm][hf]);
        qr[kQ + 8 * step + t] = (uint8_t)kb[hh][0];
        qr[kQ + 8 * step + 4 + t] = (uint8_t)kb[hh][1];
    }
}

// The W8A8 group codes of bf16(o) (q8g.cuh): head h's dims 64 k + 32 i .. + 31 (j / 4 = i) are a group, so its amax is
// two butterfly steps of fmaxf.
__device__ __forceinline__ void store_q8(const AttArgs& a, int r, int k, const uint32_t (&w)[2][8]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int8_t* const qr = a.q8 + (size_t)r * a.ld_q8;
    float* const sr = a.xs8 + (size_t)r * (kQ / 32);
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int c0 = (g + 8 * hh) * kDim + 64 * k;
        float am[2] = {0.0f, 0.0f}, p[2];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            am[j >> 2] = fmaxf(am[j >> 2], fmaxf(fabsf(bf16_val((uint16_t)(w[hh][j] & 0xffffu))), fabsf(bf16_val((uint16_t)(w[hh][j] >> 16)))));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            am[i] = fmaxf(am[i], __shfl_xor_sync(kFull, am[i], 1));
            am[i] = fmaxf(am[i], __shfl_xor_sync(kFull, am[i], 2));
            p[i] = kern::q8g::scale(am[i]);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {   // an even dim: the pair's codes are adjacent bytes
            const float pj = p[j >> 2];
            *reinterpret_cast<uint16_t*>(qr + kern::q8g::byte(c0 + 8 * j + 2 * t)) =
                (uint16_t)(kern::q8g::code(bf16_val((uint16_t)(w[hh][j] & 0xffffu)), pj) |
                           kern::q8g::code(bf16_val((uint16_t)(w[hh][j] >> 16)), pj) << 8);
        }
        if (t == 0) sr[c0 >> 5] = p[0], sr[(c0 >> 5) + 1] = p[1];
    }
}

// Softmax attention of the 16 heads over a row's key list (its selection, or 0..pos). The list is cut into groups of
// 64 keys = 2 chunks of 32; inside a group an online softmax over the chunks, groups merged in ascending order.
// SPLIT: one CTA per group, the group state to `part` (merge_kernel finishes); else one CTA per row merging in
// registers. Per chunk (4 warps): S = Q K^T on tensor cores (Q bf16 in registers as A, K by ldmatrix as B; warp w keys
// 8 w .. 8 w + 7, k-steps in four fixed partial sums), x 1/16, to shared memory; softmax statistics by 8 threads per head (fixed
// trees); P = p as bf16 hi + lo; O = O alpha + P V (warp w dims 64 w .. 64 w + 63, V by ldmatrix.trans, hi then lo per
// k-step). K and V arrive by cp.async (KV8: e4m3 codes through registers, decoded exactly to bf16): split form two
// chunks ahead; per-row form one stage, the next chunk's K loaded once S is computed, its V once O is updated.
template <bool SPLIT, bool KV8>
__global__ void __launch_bounds__(kAttThreads, SPLIT ? 1 : 2) attend_kernel(const AttArgs a) {
    constexpr int NST = SPLIT ? 2 : 1;
    extern __shared__ __align__(16) uint8_t smraw[];
    AttSmem<NST>& S = *reinterpret_cast<AttSmem<NST>*>(smraw);
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const Row row = a.rows[r];
    if (row.pos < 0) return;
    const int len = min(row.pos + 1, kTopK);
    const bool sparse = row.pos >= kTopK;
    const int ngroups = (len + kGroup - 1) / kGroup;
    int g0 = 0, g1 = ngroups;
    if constexpr (SPLIT) {
        g0 = blockIdx.y;
        if (g0 >= ngroups) return;
        g1 = g0 + 1;
    }
    const int c0 = 2 * g0, c1 = min(2 * g1, (len + kChunk - 1) / kChunk);
    const int32_t* list = a.sel + (size_t)r * kTopK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int hs = tid >> 3, part = tid & 7;   // softmax: head, eighth of the chunk

    if (sparse) {
        for (int i = c0 * kChunk + tid; i < min(c1 * kChunk, len); i += kAttThreads) S.lst[i] = list[i];
        __syncthreads();
    }
    auto slot_of = [&](int idx) -> size_t {
        const int p = idx < len ? (sparse ? S.lst[idx] : idx) : 0;
        return (size_t)row.base + (size_t)p;
    };
    // parts: 1 = K, 2 = V, 3 = both; one commit group.
    auto issue16 = [&](int c, int st, int parts) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int key = warp + 4 * e, idx = c * kChunk + key;
            const uint8_t* src = a.kv + slot_of(idx) * kKvRow16 + lane * 16;
            const int ph = lane ^ (key & 7);
            if (parts & 1) cp_async16(&S.K[st][key][ph], src, idx < len);
            if (parts & 2) cp_async16(&S.V[st][key][ph], src + 2 * kDim, idx < len);
        }
        cp_async_commit();
    };
    struct St8 {
        uint4 c[8];
        float s[8];
    };
    // Thread tid loads 16-byte piece tid & 15 of keys tid / 16 + 8 e (e = 0..3) of the chunk, K into c[e], V into
    // c[e + 4] (parts: 1 = K, 2 = V, 3 = both); both halves from one slot address, in the per-row form with one 16-byte
    // load of the slot's 4 scales per key (the split form has a load per scale: see store8).
    auto load8 = [&](int c, St8& x, int parts) {
        const int cp = tid & 15;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int idx = c * kChunk + (tid >> 4) + 8 * e;
            if (parts & 1) x.c[e] = make_uint4(0, 0, 0, 0), x.s[e] = 0.0f;
            if (parts & 2) x.c[e + 4] = make_uint4(0, 0, 0, 0), x.s[e + 4] = 0.0f;
            if (idx < len) {
                const uint8_t* rp = a.kv + slot_of(idx) * kKvRow8;
                if (parts & 1) x.c[e] = __ldg(reinterpret_cast<const uint4*>(rp + 16 * cp));
                if (parts & 2) x.c[e + 4] = __ldg(reinterpret_cast<const uint4*>(rp + kDim + 16 * cp));
                const float* sp = reinterpret_cast<const float*>(rp + 2 * kDim);   // K lo, K hi, V lo, V hi
                if (parts == 3 && !SPLIT) {
                    const float4 sc = __ldg(reinterpret_cast<const float4*>(sp));
                    x.s[e] = cp >> 3 ? sc.y : sc.x;
                    x.s[e + 4] = cp >> 3 ? sc.w : sc.z;
                } else {
                    if (parts & 1) x.s[e] = __ldg(sp + (cp >> 3));
                    if (parts & 2) x.s[e + 4] = __ldg(sp + 2 + (cp >> 3));
                }
            }
        }
    };
    // Per-row form: one test for all of the thread's pieces, so the fast decode runs as one straight block (with a test
    // per piece the other decode's code lies between the pieces: instruction fetch stalls). The split form (decode
    // steps, few rows) stores right after its loads: there a test over all pieces waits for every load before the first
    // decode (the fast decode is 5 % slower, 1 and 8 rows at 128K tokens), so it uses the plain decode per piece, which
    // starts on each piece as it arrives.
    auto store8 = [&](int st, const St8& x, int parts) {   // x.c[0..3]: K pieces, x.c[4..7]: V pieces
        bool fast = !SPLIT;
#pragma unroll
        for (int e = 0; e < 8; ++e)
            if (parts & (e < 4 ? 1 : 2)) fast = fast && e4m3x16_fast_ok(x.c[e], x.s[e]);
        auto put = [&](int e, const uint32_t (&o)[8]) {
            const int key = (tid >> 4) + 8 * (e & 3), cp = tid & 15;
            uint4* dst = e >> 2 ? &S.V[st][key][0] : &S.K[st][key][0];
            dst[(2 * cp) ^ (key & 7)] = make_uint4(o[0], o[1], o[2], o[3]);
            dst[(2 * cp + 1) ^ (key & 7)] = make_uint4(o[4], o[5], o[6], o[7]);
        };
        if (fast) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!(parts & (e < 4 ? 1 : 2))) continue;
                uint32_t o[8];
                e4m3x16_fast(x.c[e], x.s[e], o);
                put(e, o);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (!(parts & (e < 4 ? 1 : 2))) continue;
                uint32_t o[8];
                e4m3x16_slow(x.c[e], x.s[e], o);
                put(e, o);
            }
        }
    };

    // Q as A fragments: k-step s covers dims 16 s .. 16 s + 15; rows = heads.
    uint32_t qf[16][4];
    {
        const size_t qb = (size_t)r * a.ld_q;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int d0 = 16 * s + 2 * t;
            qf[s][0] = load_in2(a.q, a.in, qb + (size_t)g * kDim + d0);
            qf[s][1] = load_in2(a.q, a.in, qb + (size_t)(g + 8) * kDim + d0);
            qf[s][2] = load_in2(a.q, a.in, qb + (size_t)g * kDim + d0 + 8);
            qf[s][3] = load_in2(a.q, a.in, qb + (size_t)(g + 8) * kDim + d0 + 8);
        }
    }

    // KV8: the codes in flight. Split form: chunk c + 2's, loaded at the top of chunk c, stored at its end. Per-row
    // form: chunk c + 1's K and V, each half reloaded with chunk c + 2's as soon as it is stored, so a load has a whole
    // chunk's work to arrive (loaded at the top, K would have only S = Q K^T before its store).
    St8 x;
    if constexpr (KV8) {
        load8(c0, x, 3);
        store8(0, x, 3);
        if (NST == 2 && c0 + 1 < c1) load8(c0 + 1, x, 3), store8(NST - 1, x, 3);
        if (NST == 1 && c0 + 1 < c1) load8(c0 + 1, x, 3);
    } else if constexpr (NST == 2) {
        issue16(c0, 0, 3);
        if (c0 + 1 < c1) issue16(c0 + 1, 1, 3);
    } else {
        issue16(c0, 0, 1);
        issue16(c0, 0, 2);
    }

    float o[8][4], ot[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[j][e] = 0.0f, ot[j][e] = 0.0f;
    float m_run = -INFINITY, l_run = 0.0f;                                    // softmax thread's head hs
    float Ma = -INFINITY, La = 0.0f, Mb = -INFINITY, Lb = 0.0f;               // per-row merge: heads g, g + 8

    for (int c = c0; c < c1; ++c) {
        const int st = NST == 2 ? (c - c0) & 1 : 0;
        if constexpr (KV8) {
            if (NST == 2 && c + NST < c1) load8(c + NST, x, 3);
        } else if constexpr (NST == 2) {
            if (c + 1 < c1) cp_async_wait<1>();
            else cp_async_wait<0>();
        } else {
            cp_async_wait<1>();   // K(c); V(c) may still be on its way
        }
        __syncthreads();
        // S = Q K^T for keys 8 warp .. 8 warp + 7 of the chunk.
        float sa[4];
        {
            // Four independent accumulators (k-steps 4 q .. 4 q + 3 and 4 q + 16 ..: s2 = q, q + 4), summed (0 + 1) +
            // (2 + 3): as one 16-deep mma chain per chunk they would be the kernel's largest stall after the list reads.
            float acc[4][4] = {};
            const int key = 8 * warp + (lane & 7);
#pragma unroll
            for (int s2 = 0; s2 < 8; ++s2) {
                uint32_t b[4];
                ldsm_x4(b, &S.K[st][key][(4 * s2 + (lane >> 3)) ^ (key & 7)]);
                mma_bf16(acc[s2 & 3], qf[2 * s2], b[0], b[1]);
                mma_bf16(acc[s2 & 3], qf[2 * s2 + 1], b[2], b[3]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) sa[e] = (acc[0][e] + acc[1][e]) + (acc[2][e] + acc[3][e]);
            const int kk = 8 * warp + 2 * t, idx = c * kChunk + kk;
            S.S[g][kk] = idx < len ? sa[0] * kAttScale : -INFINITY;
            S.S[g][kk + 1] = idx + 1 < len ? sa[1] * kAttScale : -INFINITY;
            S.S[g + 8][kk] = idx < len ? sa[2] * kAttScale : -INFINITY;
            S.S[g + 8][kk + 1] = idx + 1 < len ? sa[3] * kAttScale : -INFINITY;
        }
        __syncthreads();
        if (NST == 1 && c + 1 < c1) {   // every warp is past its K reads
            if constexpr (KV8) {
                store8(0, x, 1);
                if (c + 2 < c1) load8(c + 2, x, 1);
            } else {
                issue16(c + 1, 0, 1);
            }
        }
        {
            // Online softmax, 8 threads per head (4 keys each), max and sum by fixed xor trees.
            const float4 sv = *reinterpret_cast<const float4*>(&S.S[hs][4 * part]);
            float mc = fmaxf(fmaxf(sv.x, sv.y), fmaxf(sv.z, sv.w));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 1));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 2));
            mc = fmaxf(mc, __shfl_xor_sync(kFull, mc, 4));
            const float mn = fmaxf(m_run, mc);   // finite: the first chunk of a group has a key
            const float al = expf(m_run - mn);
            const float p0 = expf(sv.x - mn), p1 = expf(sv.y - mn), p2 = expf(sv.z - mn), p3 = expf(sv.w - mn);
            float ps = (p0 + p1) + (p2 + p3);
            ps += __shfl_xor_sync(kFull, ps, 1);
            ps += __shfl_xor_sync(kFull, ps, 2);
            ps += __shfl_xor_sync(kFull, ps, 4);
            l_run = fmaf(l_run, al, ps);
            m_run = mn;
            const float h0 = bf16_round(p0), h1 = bf16_round(p1), h2 = bf16_round(p2), h3 = bf16_round(p3);
            *reinterpret_cast<uint2*>(&S.Ph[hs][4 * part]) = make_uint2(pack_bf16(h0, h1), pack_bf16(h2, h3));
            *reinterpret_cast<uint2*>(&S.Pl[hs][4 * part]) =
                make_uint2(pack_bf16(p0 - h0, p1 - h1), pack_bf16(p2 - h2, p3 - h3));
            if (part == 0) S.alpha[hs] = al, S.mg[hs] = m_run, S.lg[hs] = l_run;
        }
        if (NST == 1 && !KV8) {   // V(c)
            if (c + 1 < c1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncthreads();
        {
            const float a0 = S.alpha[g], a1 = S.alpha[g + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) o[j][0] *= a0, o[j][1] *= a0, o[j][2] *= a1, o[j][3] *= a1;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t ph[4], pl[4];
                const int prow = (lane & 7) + 8 * ((lane >> 3) & 1), pcol = 16 * ks + 8 * (lane >> 4);
                ldsm_x4(ph, &S.Ph[prow][pcol]);
                ldsm_x4(pl, &S.Pl[prow][pcol]);
                const int key = 16 * ks + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
                for (int qd = 0; qd < 4; ++qd) {
                    uint32_t vb[4];
                    ldsm_x4_t(vb, &S.V[st][key][(8 * warp + 2 * qd + (lane >> 4)) ^ (key & 7)]);
                    mma_bf16(o[2 * qd], ph, vb[0], vb[1]);
                    mma_bf16(o[2 * qd], pl, vb[0], vb[1]);
                    mma_bf16(o[2 * qd + 1], ph, vb[2], vb[3]);
                    mma_bf16(o[2 * qd + 1], pl, vb[2], vb[3]);
                }
            }
        }
        if ((c & 1) || c + 1 == c1) {   // the group c / 2 is complete
            if constexpr (SPLIT) {
                float* P = a.part + ((size_t)r * kMaxGroups + (size_t)(c >> 1)) * kPartFloats;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = 64 * warp + 8 * j + 2 * t;
                    *reinterpret_cast<float2*>(P + g * kDim + d) = make_float2(o[j][0], o[j][1]);
                    *reinterpret_cast<float2*>(P + (g + 8) * kDim + d) = make_float2(o[j][2], o[j][3]);
                }
                if (tid < kHeads) P[kQ + tid] = S.mg[tid], P[kQ + kHeads + tid] = S.lg[tid];
            } else {
                float fa, fb, ga, gb;
                merge_state(Ma, La, S.mg[g], S.lg[g], fa, fb);
                merge_state(Mb, Lb, S.mg[g + 8], S.lg[g + 8], ga, gb);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    ot[j][0] = fmaf(o[j][0], fb, ot[j][0] * fa);
                    ot[j][1] = fmaf(o[j][1], fb, ot[j][1] * fa);
                    ot[j][2] = fmaf(o[j][2], gb, ot[j][2] * ga);
                    ot[j][3] = fmaf(o[j][3], gb, ot[j][3] * ga);
                    o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
                }
                m_run = -INFINITY, l_run = 0.0f;
            }
        }
        __syncthreads();
        if (c + NST < c1) {   // NST 1: every warp is past its V reads
            if constexpr (KV8) {
                store8(st, x, NST == 2 ? 3 : 2);
                if (NST == 1 && c + 2 < c1) load8(c + 2, x, 2);
            } else {
                issue16(c + NST, st, NST == 2 ? 3 : 2);
            }
        }
    }
    if constexpr (!SPLIT) {
        if (a.a4) {
            // The A4 rows of bf16(o) (a4p.cuh: kern/prod's pass's bytes). The CTA holds the whole row, so its unit is a
            // CTA-wide amax (S is free after the loop's last barrier: alpha takes the warps' maxima). Warp w of head h
            // holds the 64-value step 4 h + w; in it lanes 4 g .. 4 g + 3 hold the pairs t of 16-value block b (j = 2 b +
            // half), so a block's amax is a reduction over 4 lanes, and transpose4 turns the lanes' code bytes into words.
            uint32_t w[2][8];
            float am = 0.0f;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float Lh = hh ? Lb : La;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    w[hh][j] = pack_bf16(ot[j][2 * hh] / Lh, ot[j][2 * hh + 1] / Lh);
                    am = fmaxf(am, fmaxf(fabsf(bf16_val((uint16_t)(w[hh][j] & 0xffffu))), fabsf(bf16_val((uint16_t)(w[hh][j] >> 16)))));
                    if (a.out16)
                        *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + (g + 8 * hh) * kDim + 64 * warp + 8 * j + 2 * t) =
                            w[hh][j];
                }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, m));
            if (lane == 0) S.alpha[warp] = am;
            __syncthreads();
            am = fmaxf(fmaxf(S.alpha[0], S.alpha[1]), fmaxf(S.alpha[2], S.alpha[3]));
            const float u = kern::a4p::unit(am);
            if (tid == 0) a.a4u[r] = u;
            store_a4(a, r, warp, w, u);
        } else if (a.q8) {
            uint32_t w[2][8];
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float Lh = hh ? Lb : La;
                    w[hh][j] = pack_bf16(ot[j][2 * hh] / Lh, ot[j][2 * hh + 1] / Lh);
                    if (a.out16)
                        *reinterpret_cast<uint32_t*>(a.out16 + (size_t)r * a.ld_out16 + (g + 8 * hh) * kDim + 64 * warp + 8 * j + 2 * t) =
                            w[hh][j];
                }
            store_q8(a, r, warp, w);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = 64 * warp + 8 * j + 2 * t;
                store_out(a, r, g * kDim + d, ot[j][0] / La, ot[j][1] / La);
                store_out(a, r, (g + 8) * kDim + d, ot[j][2] / Lb, ot[j][3] / Lb);
            }
        }
    }
}

// ---------------------------------------------------------------- prompt attention in 8 bits (Layer::att8)
#include "kern/dsa/share.cuh"

// The split form's end: per (row, head) the group states in ascending order, then O / L. Thread = dim. Every load is
// issued before the first merge step (a loop of dependent loads takes about 20 us).
__global__ void __launch_bounds__(kDim) merge_kernel(const AttArgs a) {
    __shared__ float mg_s[kMaxGroups], lg_s[kMaxGroups];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const Row row = a.rows[r];
    if (row.pos < 0) return;
    const int len = min(row.pos + 1, kTopK), ng = (len + kGroup - 1) / kGroup;
    const float* P = a.part + (size_t)r * kMaxGroups * kPartFloats;
    if (d < ng) {
        mg_s[d] = P[(size_t)d * kPartFloats + kQ + h];
        lg_s[d] = P[(size_t)d * kPartFloats + kQ + kHeads + h];
    }
    float og[kMaxGroups];
#pragma unroll
    for (int i = 0; i < kMaxGroups; ++i) og[i] = i < ng ? P[(size_t)i * kPartFloats + h * kDim + d] : 0.0f;
    __syncthreads();
    float M = -INFINITY, L = 0.0f, O = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxGroups; ++i)
        if (i < ng) {
            float fa, fb;
            merge_state(M, L, mg_s[i], lg_s[i], fa, fb);
            O = fmaf(og[i], fb, O * fa);
        }
    const float v = O / L;
    const size_t i = (size_t)h * kDim + d;
    if (a.q8) {   // the W8A8 group codes of bf16(o) too (q8g.cuh): a group of 32 dims is one warp
        const uint16_t b = bf16_bits(v);
        if (a.out16) a.out16[(size_t)r * a.ld_out16 + i] = b;
        const float f = bf16_val(b);
        float am = fabsf(f);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, m));
        const float p = kern::q8g::scale(am);
        a.q8[(size_t)r * a.ld_q8 + kern::q8g::byte((int)i)] = (int8_t)kern::q8g::code(f, p);
        if ((d & 31) == 0) a.xs8[(size_t)r * (kQ / 32) + (i >> 5)] = p;
    } else if (a.out16) {
        a.out16[(size_t)r * a.ld_out16 + i] = bf16_bits(v);
    } else if (a.out) {
        a.out[(size_t)r * a.ld_out + i] = v;
    }
}

// ---------------------------------------------------------------- index_norm

__global__ void __launch_bounds__(256) index_norm_kernel(const uint16_t* x, int ldx, const uint16_t* w,
                                                         const uint16_t* b, uint16_t* out, int ldo) {
    __shared__ float red[2][8];
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int kPer = kHidden / 256;
    float v[kPer];
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) v[e] = bf16_val(x[(size_t)r * ldx + tid + 256 * e]), s += v[e];
    s = warp_sum(s);
    if (lane == 0) red[0][warp] = s;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[0][i];
    const float mu = tot / (float)kHidden;
    float s2 = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) v[e] -= mu, s2 += v[e] * v[e];
    s2 = warp_sum(s2);
    if (lane == 0) red[1][warp] = s2;
    __syncthreads();
    float tot2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot2 += red[1][i];
    const float rstd = 1.0f / sqrtf(tot2 / (float)kHidden + kIdxEps);
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
        const int i = tid + 256 * e;
        out[(size_t)r * ldo + i] = bf16_bits(v[e] * rstd * bf16_val(w[i]) + bf16_val(b[i]));
    }
}

// ---------------------------------------------------------------- launch helpers

template <typename... Exp, typename... Act>
cudaError_t launch(void (*k)(Exp...), dim3 grid, int threads, size_t smem, cudaStream_t s, bool pdl, Act&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = pdl ? at : nullptr;
    cfg.numAttrs = pdl ? 1 : 0;
    return cudaLaunchKernelEx(&cfg, k, static_cast<Act&&>(args)...);
}

cudaError_t smem_attrs() {   // more than 48 KB of shared memory: once per kernel
    static const cudaError_t e = [] {
        cudaError_t r = cudaSuccess;
        const std::pair<const void*, size_t> all[] = {
            {(const void*)cut_kernel, sizeof(SelSmem)},
            {(const void*)score_kernel, sizeof(ScoreSmem)},
            {(const void*)pick_kernel<true>, sizeof(PickSmem)},
            {(const void*)pick_kernel<false>, sizeof(PickSmem)},
            {(const void*)attend_kernel<true, false>, sizeof(AttSmem<2>)},
            {(const void*)attend_kernel<false, false>, sizeof(AttSmem<1>)},
            {(const void*)attend_kernel<true, true>, sizeof(AttSmem<2>)},
            {(const void*)attend_kernel<false, true>, sizeof(AttSmem<1>)},
            {(const void*)share_kernel, sizeof(ShareSmem)},
            {(const void*)stream_kernel, sizeof(ListSmem)}};
        for (const auto& [k, bytes] : all)
            if (r == cudaSuccess) r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
        return r;
    }();
    return e;
}

int sm_count() {
    static const int n = [] {
        int dev = 0, v = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
            return 48;
        return std::max(1, v);
    }();
    return n;
}

void mark(const Layer& L, int& i, cudaStream_t s) {
    if (L.marks && i < L.marks->n) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        (void)cudaStreamIsCapturing(s, &cs);   // in a capture: an event node of the graph
        (void)cudaEventRecordWithFlags(L.marks->ev[i], s,
                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : 0u);
    }
    ++i;
}

#define DSA_TRY(x)                                  \
    do {                                            \
        const cudaError_t e_ = (x);                 \
        if (e_ != cudaSuccess) return e_;           \
    } while (0)

AttArgs att_args(const Layer& L, const Row* rows, int nrows) {
    return AttArgs{rows, nrows, L.q,        L.ld_q, L.in,    L.kv,  L.sc.sel, L.sc.part, L.out, L.ld_out,
                   L.out16,  L.ld_out16, L.q8,   L.ld_q8, L.xs8, L.a4,     L.ld_a4,   L.a4u};
}

cudaError_t attend(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, bool split, cudaStream_t s, bool pdl,
                   int& mk) {
    const AttArgs aa = att_args(L, rows, rows_cap);
    const bool kv8 = L.kv_fmt == KvFmt::fp8;
    if (split) {
        const int gy = (std::min(ctx_cap, kTopK) + kGroup - 1) / kGroup;
        DSA_TRY(launch(kv8 ? attend_kernel<true, true> : attend_kernel<true, false>, dim3(rows_cap, gy), kAttThreads,
                       sizeof(AttSmem<2>), s, pdl, aa));
        mark(L, mk, s);
        DSA_TRY(launch(merge_kernel, dim3(rows_cap, kHeads), kDim, 0, s, pdl, aa));
    } else if (L.att8) {
        const int tiles = (rows_cap + kTile - 1) / kTile;
        DSA_TRY(launch(stream_kernel, dim3(tiles), kListThreads, sizeof(ListSmem), s, pdl, rows, rows_cap, L.sc.sel, L.sc.cand));
        mark(L, mk, s);
        DSA_TRY(launch(share_kernel, dim3(tiles), 32 * kShareWarps, sizeof(ShareSmem), s, pdl, aa, L.sc.cand));
    } else {
        DSA_TRY(launch(kv8 ? attend_kernel<false, true> : attend_kernel<false, false>, dim3(rows_cap), kAttThreads,
                       sizeof(AttSmem<1>), s, pdl, aa));
    }
    mark(L, mk, s);
    return cudaSuccess;
}

SelArgs sel_args(const Layer& L, const Row* rows, int tiles) {
    return SelArgs{rows,        L.sc.scores, L.sc.ld_scores, L.sc.hist, L.sc.sel, L.sc.stats, L.sc.bitmap,
                   L.sc.ld_bitmap, L.sc.cand, L.sc.ccount, tiles};
}

PickArgs pick_args(const Layer& L, const Row* rows, int rows_cap) {
    return PickArgs{rows,        rows_cap,    L.ikc,     L.iks,        L.sc.iq,  L.sc.iw, L.sc.cand, L.sc.ccount,
                    L.sc.bound,  L.sc.samp,   L.sc.ld_samp, L.sc.sel,  L.sc.stats, 0};
}

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }
size_t align_rows(size_t rows) { return (rows + kTile - 1) / kTile * kTile; }   // of the candidates: the streams go there by tiles
int ld_scores_of(int ctx_cap) { return (ctx_cap + 3) & ~3; }
int ld_bitmap_of(int ctx_cap) { return ((ctx_cap + 31) / 32 + 3) & ~3; }

// A row's sample and, once its bound is found, its candidates share a piece.
int ld_union_of(int ctx_cap) { return std::max(ld_samp_of(ctx_cap), 2 * kCandCap); }

// The pieces of the scratch in carve order (bytes before 256-byte alignment).
struct Pieces {
    size_t b[11];
};
Pieces pieces(int rows_cap, int ctx_cap) {
    const size_t R = (size_t)rows_cap, Rs = (size_t)std::min(rows_cap, kSplitRows);
    return Pieces{{R * kIq, R * kIdxHeads * 4, Rs * (size_t)ld_scores_of(ctx_cap) * 4, Rs * kHistBins * 4, Rs * (size_t)ld_bitmap_of(ctx_cap) * 4,
                   align_rows(R) * (size_t)ld_union_of(ctx_cap) * 4, R * 4, R * kTopK * 4, Rs * kMaxGroups * kPartFloats * 4, R * sizeof(Bound), 32}};
}

}   // namespace

size_t scratch_bytes(int rows_cap, int ctx_cap) {
    const Pieces P = pieces(rows_cap, ctx_cap);
    size_t n = 0;
    for (size_t b : P.b) n += align256(b);
    return n;
}

Scratch carve(void* base, int rows_cap, int ctx_cap) {
    const Pieces P = pieces(rows_cap, ctx_cap);
    uint8_t* p = static_cast<uint8_t*>(base);
    int i = 0;
    auto take = [&] {
        uint8_t* q = p;
        p += align256(P.b[i++]);
        return q;
    };
    Scratch s;
    s.iq = take();
    s.iw = reinterpret_cast<float*>(take());
    s.ld_scores = ld_scores_of(ctx_cap);
    s.scores = reinterpret_cast<float*>(take());
    s.hist = reinterpret_cast<uint32_t*>(take());
    s.ld_bitmap = ld_bitmap_of(ctx_cap);
    s.bitmap = reinterpret_cast<uint32_t*>(take());
    s.cand = reinterpret_cast<uint32_t*>(take());
    s.ccount = reinterpret_cast<uint32_t*>(take());
    s.sel = reinterpret_cast<int32_t*>(take());
    s.part = reinterpret_cast<float*>(take());
    s.bound = reinterpret_cast<Bound*>(take());
    s.samp = s.cand, s.ld_samp = ld_union_of(ctx_cap);
    s.stats = reinterpret_cast<uint32_t*>(take());
    return s;
}

namespace {
// carve_prompt's pieces: iq, iw, sample | candidates, ccount, sel, bounds.
Pieces prompt_pieces(int rows_cap, int ctx_cap) {
    const size_t R = (size_t)rows_cap;
    return Pieces{{R * kIq, R * kIdxHeads * 4, align_rows(R) * (size_t)ld_union_of(ctx_cap) * 4, R * 4,
                   R * kTopK * 4, R * sizeof(Bound), 0, 0, 0, 0, 0}};
}
}   // namespace

size_t prompt_scratch_bytes(int rows_cap, int ctx_cap) {
    const Pieces P = prompt_pieces(rows_cap, ctx_cap);
    size_t n = 0;
    for (size_t b : P.b) n += align256(b);
    return n;
}

Scratch carve_prompt(void* base, int rows_cap, int ctx_cap) {
    const Pieces P = prompt_pieces(rows_cap, ctx_cap);
    uint8_t* p = static_cast<uint8_t*>(base);
    int i = 0;
    auto take = [&] {
        uint8_t* q = p;
        p += align256(P.b[i++]);
        return q;
    };
    Scratch s;
    s.iq = take();
    s.iw = reinterpret_cast<float*>(take());
    s.samp = s.cand = reinterpret_cast<uint32_t*>(take());
    s.ld_samp = ld_union_of(ctx_cap);
    s.ccount = reinterpret_cast<uint32_t*>(take());
    s.sel = reinterpret_cast<int32_t*>(take());
    s.bound = reinterpret_cast<Bound*>(take());
    s.zeroed = false;
    return s;
}

cudaError_t append(const Layer& L, const Row* rows, int rows_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    return launch(append_kernel, dim3(rows_cap), 256, 0, s, pdl, L, rows);
}

cudaError_t decode(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (rows_cap > kSplitRows || L.a4 || L.att8) return cudaErrorInvalidValue;
    DSA_TRY(smem_attrs());
    int mk = 0;
    DSA_TRY(append(L, rows, rows_cap, s, pdl));
    mark(L, mk, s);
    if (ctx_cap > kTopK) {
        // Scores: the 256-key blocks interleaved over one CTA per SM (the bits do not depend on the grid).
        const int ny = std::max(1, std::min((ctx_cap + 255) / 256, (48 + rows_cap - 1) / rows_cap));
        const ScoreArgs ca{rows, L.ikc, L.iks, L.sc.iq, L.sc.iw, L.sc.scores, L.sc.ld_scores, L.sc.hist};
        DSA_TRY(launch(score_kernel, dim3(rows_cap, ny), kScoreWarps * 32, sizeof(ScoreSmem), s, pdl, ca));
        mark(L, mk, s);
        // Filter: steps of 4096 positions, at most about four CTAs per SM.
        const int nt = (ctx_cap + kFiltTile - 1) / kFiltTile;
        int tiles = 1;
        while ((long long)rows_cap * ((nt + tiles - 1) / tiles) > 192) tiles *= 2;
        const SelArgs sa = sel_args(L, rows, tiles);
        DSA_TRY(launch(filter_kernel, dim3(rows_cap, (nt + tiles - 1) / tiles), kFiltThreads, 0, s, pdl, sa));
        mark(L, mk, s);
        DSA_TRY(launch(cut_kernel, dim3(rows_cap), kSelThreads, sizeof(SelSmem), s, pdl, sa));
        mark(L, mk, s);
    }
    return attend(L, rows, rows_cap, ctx_cap, true, s, pdl, mk);
}

cudaError_t prompt(const Layer& L, const Row* rows, int rows_cap, int ctx_cap, cudaStream_t s, bool pdl) {
    if (rows_cap <= 0) return cudaSuccess;
    if (ctx_cap > kMaxCtx) return cudaErrorInvalidValue;
    if (L.att8 && L.kv_fmt != KvFmt::fp8) return cudaErrorInvalidValue;
    if (L.a4 && (prompt_split(L, rows_cap) || L.q8 || !L.a4u || L.ld_a4 < kQ + kQ / 8 || L.ld_a4 % 16)) return cudaErrorInvalidValue;
    DSA_TRY(smem_attrs());
    int mk = 0;
    DSA_TRY(append(L, rows, rows_cap, s, pdl));
    mark(L, mk, s);
    if (ctx_cap > kTopK) {
        // The passes: CTA (x, y) takes a tile of rows and the pieces y, y + ny, .. of the keys; about 32 CTAs per SM.
        PickArgs pa = pick_args(L, rows, rows_cap);
        const int tiles = (rows_cap + kPickRows - 1) / kPickRows, nsm = sm_count();
        const auto pass = [&](auto* k, int keys) {
            const int pieces = (keys + kPieceKeys - 1) / kPieceKeys, ny = std::min(pieces, std::max(1, (32 * nsm + tiles - 1) / tiles));
            return launch(k, dim3(tiles, ny), kScoreWarps * 32, sizeof(PickSmem), s, pdl, pa);
        };
        const bool sample = sampled(ctx_cap - 1);
        if (sample) DSA_TRY(pass(pick_kernel<true>, ld_samp_of(ctx_cap)));
        DSA_TRY(launch(bound_kernel, dim3(rows_cap), kBoundThreads, 0, s, pdl, pa));
        mark(L, mk, s);
        DSA_TRY(pass(pick_kernel<false>, ctx_cap));
        mark(L, mk, s);
        if (sample) {   // (a row that is not sampled lists all its keys: it always fits)
            pa.round = 1;
            DSA_TRY(pass(pick_kernel<true>, ld_samp_of(ctx_cap)));
            DSA_TRY(launch(bound_kernel, dim3(rows_cap), kBoundThreads, 0, s, pdl, pa));
            DSA_TRY(pass(pick_kernel<false>, ctx_cap));
        }
        DSA_TRY(launch(trim_kernel, dim3(rows_cap), kTrimThreads, sizeof(TrimSmem), s, pdl, pa));
        DSA_TRY(launch(rescue_kernel, dim3(std::min(rows_cap, nsm)), kTrimThreads, sizeof(TrimSmem), s, pdl, pa));
        mark(L, mk, s);
    }
    // Few rows: one CTA per group keeps the SMs busy (needs the split scratch); same bits either way. att8 has one form.
    return attend(L, rows, rows_cap, ctx_cap, prompt_split(L, rows_cap), s, pdl, mk);
}

cudaError_t index_norm(const uint16_t* x, int ld_x, const uint16_t* w, const uint16_t* b, uint16_t* out, int ld_out,
                       int rows, cudaStream_t s, bool pdl) {
    if (rows <= 0) return cudaSuccess;
    return launch(index_norm_kernel, dim3(rows), 256, 0, s, pdl, x, ld_x, w, b, out, ld_out);
}

namespace {
// Thread = one pair of codes (all 65,536) for every scale 2^k, k = -140 .. 20: the attend's decode of a piece of that
// pair four times against e4m3x2_bf16x2. counts[0]: registers that differ; counts[1]: pairs x scales on the fast path.
__global__ void kv8_decode_check_kernel(uint32_t* counts) {
    const uint32_t c2 = blockIdx.x * blockDim.x + threadIdx.x, wv = c2 | (c2 << 16);
    const uint4 w = make_uint4(wv, wv, wv, wv);
    uint32_t bad = 0, fast = 0;
    for (int k = -140; k <= 20; ++k) {
        const float s = ldexpf(1.0f, k);
        uint32_t o[8];
        e4m3x16_bf16(w, s, o);
        const uint32_t ref = e4m3x2_bf16x2(c2, s);
        for (int i = 0; i < 8; ++i) bad += o[i] != ref;
        const uint32_t u = __float_as_uint(s);
        fast += u - (10u << 23) <= (124u << 23) && ((c2 & 0x7Fu) != 0x7Fu) && ((c2 & 0x7F00u) != 0x7F00u);
    }
    atomicAdd(&counts[0], bad);
    atomicAdd(&counts[1], fast);
}
}  // namespace

cudaError_t kv8_decode_check(uint32_t* counts, cudaStream_t s) {
    if (const cudaError_t e = cudaMemsetAsync(counts, 0, 8, s); e != cudaSuccess) return e;
    kv8_decode_check_kernel<<<256, 256, 0, s>>>(counts);
    return cudaGetLastError();
}

}   // namespace fp4::dsa
