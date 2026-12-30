// a4_tiles.cu - the products of an NVFP4 matrix with many A4 rows (prod.h prod_a4_rows): one CTA per SM works through tiles of
// 256 weight rows x 128 rows, fed by TMA through a ring of steps in shared memory.
//
// What such a product costs besides the tensor cores is waiting, so nothing here waits for the whole CTA. A step (64 values of
// K) lies in a slot of the ring with an mbarrier of its own; the warp that leaves a slot last sends for the step that comes into
// it next, of the next tile at the end of this one. A warp takes a step's fragments into registers while its products of the
// step before still run, and when it stores a finished tile the other warp of its scheduler has the tensor cores to itself.
//
// The order of a sum is that of tile_core.cuh's kFP4x2 tiles, steps ascending, term 0 before term 1, one accumulator over K:
// every shape and row count gives the same bits.
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "kern/prod/prod.h"
#include "kern/prod/prod_core.cuh"
#include "kern/prod/ptx.cuh"
#include "kern/prod/tile_core.cuh"
#include "kern/prod/tma.cuh"

namespace fp4::kern {
namespace {

using namespace tma;
using prodcore::sfor;
constexpr int kSMs = 48;
constexpr int kMI = 4;   // a warp's m16 tiles

struct Args {
    int M, K, ncap;
    const int* n_live;
    float scale2;
    RowsOut y;
    int ldy, mt, gm;   // tiles of weight rows, how many of them all rows meet before the next ones
};

// WM x WN warps with 64 weight rows x 8 NI rows each. ST steps are in the ring.
template <int WM, int WN, int NI, int ST>
struct Shape {
    static constexpr int kBM = 64 * WM, kBN = 8 * NI * WN, kWarps = WM * WN, kThreads = 32 * kWarps;
    static_assert(ST == 4 || ST == 5, "two entries of scales");
    static constexpr int kCA = kBM * 32, kSlot = kCA + kBN * 64;            // a step: the weights' codes, the rows'
    static constexpr int kSA = kBM * 16, kScales = kSA + kBN * 32;          // block scales of 4 steps, the same way
    static constexpr int kOffS = ST * kSlot, kOffU = kOffS + 2 * kScales;   // scales and units have two entries each
    // a barrier per slot, a count of the warps that have left it, and the places of 4 tiles
    static constexpr int kOffFull = kOffU + 2 * kBN * 4, kOffLeft = kOffFull + ST * 8, kOffT = kOffLeft + (ST * 4 + 7) / 8 * 8;
    static constexpr int kBytes = kOffT + 4 * 8 + 128;                      // + alignment
};

// Counts up and starts again at 0 after `last`; the count before.
__device__ __forceinline__ int count_to(uint32_t cnt, int last) {
    int r;
    asm volatile("atom.relaxed.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(r) : "r"(cnt), "r"(last) : "memory");
    return r;
}
// threadIdx.x read anew: what follows from the first one does not live through the loop over K, which needs every register
__device__ __forceinline__ int tid_anew() {
    int r;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(r) :: "memory");
    return r;
}

template <int WM, int WN, int NI, int ST>
__global__ void __launch_bounds__(Shape<WM, WN, NI, ST>::kThreads, 1)
    a4_tiles_kernel(const __grid_constant__ CUtensorMap tA, const __grid_constant__ CUtensorMap tB, const __grid_constant__ CUtensorMap tSA,
                    const __grid_constant__ CUtensorMap tSB, const __grid_constant__ CUtensorMap tU, const __grid_constant__ Args a) {
    using S_ = Shape<WM, WN, NI, ST>;
    constexpr int kSlot = S_::kSlot;
    ptx::pdl_trigger();
    extern __shared__ __align__(128) uint8_t smraw[];
    const uint32_t b0 = saddr(smraw), base = (b0 + 127u) & ~127u, full = base + S_::kOffFull, left = base + S_::kOffLeft;
    uint8_t* const sm = smraw + (base - b0);
    if (threadIdx.x == 0) {
        for (int i = 0; i < ST; ++i) mbar_init(full + 8 * i, 1), *reinterpret_cast<uint32_t*>(sm + S_::kOffLeft + 4 * i) = 0;
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    ptx::pdl_wait();   // the rows, their units and n_live come from the kernels before
    __syncthreads();
    const int n = a.n_live ? max(0, min(*a.n_live, a.ncap)) : a.ncap, jobs = a.mt * ((n + S_::kBN - 1) / S_::kBN);
    const int steps = a.K / 64;
    // A job's first weight row and first row. Tiles that run at the same time share a panel of weights in the L2 cache, and rows
    auto tile = [&](int job) {
        const int per = a.gm * ((n + S_::kBN - 1) / S_::kBN), grp = job / per, rem = job % per, gs = min(a.gm, a.mt - grp * a.gm);
        return make_int2((grp * a.gm + rem % gs) * S_::kBM, rem / gs * S_::kBN);
    };
    int2* const tiles = reinterpret_cast<int2*>(sm + S_::kOffT);
    // Step ls of the jn-th job into a slot; sg: the scales' entry
    auto issue = [&](int jn, int ls, int slot, int sg) {
        const int2 T = tiles[jn & 3];
        const uint32_t fb = full + 8 * slot, d = base + slot * kSlot;
        const bool sc = (ls & 3) == 0, first = ls == 0;
        mbar_expect(fb, kSlot + (sc ? S_::kScales : 0) + (first ? S_::kBN * 4 : 0));
        tma3(d, &tA, 0, ls, T.x / 16, fb);
        tma2(d + S_::kCA, &tB, 16 * ls, T.y, fb);
        if (sc) {
            const uint32_t e = base + S_::kOffS + sg * S_::kScales;
            tma3(e, &tSA, 0, ls >> 2, T.x / 16, fb);
            tma2(e + S_::kSA, &tSB, 2 * ls, T.y, fb);
        }
        if (first) tma2(base + S_::kOffU + (jn & 1) * S_::kBN * 4, &tU, T.y, 0, fb);
    };
    if (static_cast<int>(blockIdx.x) >= jobs) return;
    if (threadIdx.x == 0) {
        tiles[0] = tile(blockIdx.x);
        for (int i = 0; i < ST; ++i) issue(0, i, i, i >> 2);   // K >= 512: at least eight steps
    }
    __syncthreads();

    float cur[kMI][NI][4];
#pragma unroll
    for (int mi = 0; mi < kMI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) cur[mi][ni][e] = 0.f;
    // Of the current step: its slot and the phase of its barriers; the scales' and the units' entries
    int slot = 0, par = 0, sg = 0;
    for (int jn = 0, job = blockIdx.x; job < jobs; job += gridDim.x, ++jn) {
        if ((threadIdx.x & 31) == 0 && job + static_cast<int>(gridDim.x) < jobs) tiles[(jn + 1) & 3] = tile(job + gridDim.x);   // every warp: the same
        // The warp has step ls in registers. The last one sends for the step that comes next into the slot.
        auto leave = [&](int ls) {
            __syncwarp();
            if ((threadIdx.x & 31) == 0 && count_to(left + 4 * slot, S_::kWarps - 1) == S_::kWarps - 1) {
                const int s2 = sg ^ ((((ls & 3) + ST) >> 2) & 1);
                if (ls + ST < steps) issue(jn, ls + ST, slot, s2);
                else if (job + static_cast<int>(gridDim.x) < jobs) issue(jn + 1, ls + ST - steps, slot, s2);
            }
        };
        auto next = [&] {
            if (++slot == ST) slot = 0, par ^= 1;
        };
        bool live;
        {
            const int2 T = tiles[jn & 3];
            const int w = threadIdx.x >> 5;
            live = T.x + 64 * (w % WM) < a.M && T.y + w / WM * NI * 8 < n;
        }
        if (!live) {   // the other warps' part of the last tiles
            for (int ls = 0; ls < steps; ++ls) {
                mbar_wait(full + 8 * slot, par);
                leave(ls);
                next();
                if ((ls & 3) == 3) sg ^= 1;
            }
            continue;
        }
        {
            // Any weight row can stand in any row of a product: lane (g, t)'s row g of the mi-th product is row 4 (g % 2) + mi
            // of m16 tile g / 2 of the warp's (and 8 rows further), so a lane's outputs lie side by side.
            const int tid = tid_anew(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, wm = warp % WM, wn = warp / WM;
            const int tl = 4 * wm + (g >> 1), gp = 4 * (g & 1);
            const uint32_t sel = (t & 1) ? 0x7362u : 0x5140u;
            const uint8_t* const la = sm + tl * 512 + (gp * 4 + t) * 16;
            const uint8_t* const ls = sm + S_::kOffS + tl * 256 + gp * 32;
            const uint8_t* const lb = sm + S_::kCA + (wn * NI * 8 + g) * 64 + t * 16;
            const uint8_t* const lr = sm + S_::kOffS + S_::kSA + (wn * NI * 8 + g) * 32;
            uint4 A[kMI], A2[kMI], B[NI], B2;             // this step's fragments and those of the next one
            uint32_t S[kMI][4], S2[kMI][4];
            uint2 Q[NI], Q2;
            auto load_a = [&](int sl, uint4 (&x)[kMI]) {
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) x[mi] = *reinterpret_cast<const uint4*>(la + sl * kSlot + mi * 64);
            };
            auto load_b = [&](int ni, int sl, int i, int s, uint4& b, uint2& q) {   // both terms' codes and scales
                b = *reinterpret_cast<const uint4*>(lb + sl * kSlot + ni * 512);
                q = *reinterpret_cast<const uint2*>(lr + s * S_::kScales + ni * 256 + i * 8);
            };
            auto load_s = [&](int s, uint32_t (&x)[kMI][4]) {   // the scale words of 4 steps
#pragma unroll
                for (int mi = 0; mi < kMI; ++mi) {
                    const uint4 u = *reinterpret_cast<const uint4*>(ls + s * S_::kScales + mi * 32);
                    const uint4 v = *reinterpret_cast<const uint4*>(ls + s * S_::kScales + mi * 32 + 16);
                    x[mi][0] = __byte_perm(u.x, v.x, sel), x[mi][1] = __byte_perm(u.y, v.y, sel);
                    x[mi][2] = __byte_perm(u.z, v.z, sel), x[mi][3] = __byte_perm(u.w, v.w, sel);
                }
            };
            mbar_wait(full + 8 * slot, par);
            load_a(slot, A), load_s(sg, S), load_b(0, slot, 0, sg, B[0], Q[0]);
            for (int k0 = 0; k0 < steps; k0 += 4) {
                sfor<4>([&](auto ii) {
                    constexpr int i = decltype(ii)::value;
                    // Behind the loads of a fragment stand the 8 products of the n8 tile before it
                    sfor<NI>([&](auto kk) {
                        constexpr int ni = decltype(kk)::value;
                        if constexpr (ni + 1 < NI) {
                            load_b(ni + 1, slot, i, sg, B[ni + 1], Q[ni + 1]);
                            if constexpr (ni + 2 == NI) leave(k0 + i), next();
                        } else {
                            if (i < 3 || k0 + 4 < steps) {
                                mbar_wait(full + 8 * slot, par);
                                load_a(slot, A2), load_b(0, slot, (i + 1) & 3, i == 3 ? sg ^ 1 : sg, B2, Q2);
                                if constexpr (i == 3) load_s(sg ^ 1, S2);
                            }
                        }
#pragma unroll
                        for (int mi = 0; mi < kMI; ++mi) tilecore::mma_fp4(cur[mi][ni], A[mi], B[ni].x, B[ni].y, S[mi][i], Q[ni].x);
#pragma unroll
                        for (int mi = 0; mi < kMI; ++mi) tilecore::mma_fp4(cur[mi][ni], A[mi], B[ni].z, B[ni].w, S[mi][i], Q[ni].y);
                    });
                    B[0] = B2, Q[0] = Q2;
#pragma unroll
                    for (int mi = 0; mi < kMI; ++mi) {
                        A[mi] = A2[mi];
                        if constexpr (i == 3)
#pragma unroll
                            for (int q = 0; q < 4; ++q) S[mi][q] = S2[mi][q];
                    }
                });
                sg ^= 1;
            }
        }
        // A lane holds 4 outputs side by side and the 4 that lie 8 rows further, of 2 NI rows
        const int tid = tid_anew(), lane = tid & 31, warp = tid >> 5, g = lane >> 2, wn = warp / WM;
        const int2 T = tiles[jn & 3];
        const int gp = 4 * (g & 1), m = T.x + 64 * (warp % WM) + 16 * (g >> 1), c0 = wn * NI * 8 + 2 * (lane & 3);
        const float* units = reinterpret_cast<const float*>(sm + S_::kOffU + (jn & 1) * S_::kBN * 4) + c0;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int c = 8 * ni + e;
                const float u = units[c];
                float v[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int mi = 0; mi < kMI; ++mi) v[h][mi] = __fmul_rn(__fmul_rn(cur[mi][ni][e + 2 * h], a.scale2), u);
                const bool ok = m < a.M && T.y + c0 + c < n;
                const size_t o = static_cast<size_t>(T.y + c0 + c) * a.ldy + m;
                if (a.y.b16) {   // lanes g and g + 1 have a sector together: rows 0-7 go to the first, 8-15 to the second
                    const uint32_t lo0 = ptx::pack_bf16(v[0][0], v[0][1]), lo1 = ptx::pack_bf16(v[0][2], v[0][3]);
                    const uint32_t hi0 = ptx::pack_bf16(v[1][0], v[1][1]), hi1 = ptx::pack_bf16(v[1][2], v[1][3]);
                    const bool odd = (g & 1) != 0;
                    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, odd ? lo0 : hi0, 4), x1 = __shfl_xor_sync(0xffffffffu, odd ? lo1 : hi1, 4);
                    uint16_t* p = static_cast<uint16_t*>(a.y.p) + o + 2 * gp;
                    if (ok) *reinterpret_cast<uint4*>(p) = odd ? make_uint4(x0, x1, hi0, hi1) : make_uint4(lo0, lo1, x0, x1);
                } else if (ok) {
                    float* p = static_cast<float*>(a.y.p) + o + gp;
                    *reinterpret_cast<float4*>(p) = make_float4(v[0][0], v[0][1], v[0][2], v[0][3]);
                    *reinterpret_cast<float4*>(p + 8) = make_float4(v[1][0], v[1][1], v[1][2], v[1][3]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int mi = 0; mi < kMI; ++mi) cur[mi][ni][e + 2 * h] = 0.f;
            }
    }
}

template <int WM, int WN, int NI, int ST>
cudaError_t shaped(const ProdMatrix& m, const uint8_t* q, int ldq, const float* u, const RowsOut& y, int ldy, int ncap, const int* n_live,
                   cudaStream_t st, bool pdl) {
    using S_ = Shape<WM, WN, NI, ST>;
    static const cudaError_t attr = cudaFuncSetAttribute(a4_tiles_kernel<WM, WN, NI, ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, S_::kBytes);
    if (attr != cudaSuccess) return attr;
    CUtensorMap tA, tB, tSA, tSB, tU;
    const auto dt = CU_TENSOR_MAP_DATA_TYPE_UINT32;
    const cuuint64_t kq = static_cast<cuuint64_t>(m.K), mq = static_cast<cuuint64_t>(m.M / 16), nq = static_cast<cuuint64_t>(ncap);
    // weights: [M / 16][K / 64][512 bytes], a box is one step of the tile's m16 tiles; their scales [M / 16][K / 256][256 bytes]
    const cuuint64_t da[3] = {128, kq / 64, mq}, sa[2] = {512, kq * 8}, dsa[3] = {64, kq / 256, mq}, ssa[2] = {256, kq};
    const cuuint32_t ba[3] = {128, 1, 4 * WM}, bsa[3] = {64, 1, 4 * WM};
    // rows: a box is one step (64 bytes) of the tile's rows, or the scales of 4 steps (32 bytes behind the K bytes of codes)
    const cuuint64_t db[2] = {kq / 4, nq}, dsb[2] = {kq / 32, nq}, sb[1] = {static_cast<cuuint64_t>(ldq)};
    const cuuint32_t bb[2] = {16, S_::kBN}, bsb[2] = {8, S_::kBN};
    const cuuint64_t du[2] = {nq, 1}, su[1] = {(nq * 4 + 15) & ~cuuint64_t{15}};
    const cuuint32_t bu[2] = {S_::kBN, 1};
    if (!tensor_map(tA, dt, 3, m.w, da, sa, ba, CU_TENSOR_MAP_SWIZZLE_NONE) || !tensor_map(tB, dt, 2, q, db, sb, bb, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !tensor_map(tSA, dt, 3, m.s, dsa, ssa, bsa, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !tensor_map(tSB, dt, 2, q + m.K, dsb, sb, bsb, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !tensor_map(tU, dt, 2, u, du, su, bu, CU_TENSOR_MAP_SWIZZLE_NONE))
        return cudaErrorInvalidValue;
    const int mt = (m.M + S_::kBM - 1) / S_::kBM, nt = (ncap + S_::kBN - 1) / S_::kBN;
    const int gm = std::max(1, std::min(mt, static_cast<int>(6.0e6 / (static_cast<double>(S_::kBM) * m.K * 0.5625))));
    const Args a{m.M, m.K, ncap, n_live, m.scale2, y, ldy, mt, gm};
    return prodcore::launch(a4_tiles_kernel<WM, WN, NI, ST>, std::min(mt * nt, kSMs), S_::kThreads, S_::kBytes, st, pdl, tA, tB, tSA, tSB, tU, a);
}

// The time of a launch in units of a 256 x 128 tile: the tiles the busiest SM takes. A 128 x 128 tile has half the products, but
// its warps too few accumulators to fill the tensor cores as well.
double cost(int M, int n, int bm, double tile) {
    const int jobs = (M + bm - 1) / bm * ((n + 127) / 128);
    return (jobs + kSMs - 1) / kSMs * tile;
}

}  // namespace

cudaError_t prod_a4_rows(const ProdMatrix& m, const uint8_t* q, int ldq, const float* u, RowsOut y, int ldy, int ncap,
                         const int* n_live, cudaStream_t stream, bool pdl, int shape) {
    const auto aligned = [](const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 16 == 0; };
    if (m.fmt != WFmt::nvfp4 || m.M < 16 || m.M % 16 || m.K < 512 || m.K % 256 || ncap < 1 || ldq < a4_row_bytes(m.K) || ldq % 16 ||
        ldy < m.M || ldy % 8 || !aligned(m.w) || !aligned(m.s) || !aligned(q) || !aligned(u) || !aligned(y.p))
        return cudaErrorInvalidValue;
    if (shape == 0) shape = cost(m.M, ncap, 256, 1.0) <= cost(m.M, ncap, 128, 0.6) ? 1 : 2;
    switch (shape) {
    case 1: return shaped<4, 2, 8, 5>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    case 2: return shaped<2, 4, 4, 5>(m, q, ldq, u, y, ldy, ncap, n_live, stream, pdl);
    default: return cudaErrorInvalidValue;
    }
}

}  // namespace fp4::kern
