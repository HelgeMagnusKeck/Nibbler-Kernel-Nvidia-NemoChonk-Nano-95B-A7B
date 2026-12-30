// a4.cu - activation rows into A4 rows (prod.h prod_a4_quantize): a CTA per row finds the row's largest value, then a4.cuh's
// two terms. a4_tiles.cu multiplies them.
#include "kern/prod/a4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "kern/prod/prod.h"
#include "kern/prod/prod_core.cuh"

namespace fp4::kern {
namespace {

// ---------------------------------------------------------------------------------------------- quantization

constexpr int kQThreads = 256;

// One CTA per row; thread t loads the chunks j 256 + t (8 values, one 16-byte load each) of a row of J 256 chunks at
// most.
template <int J, bool F16>
__global__ void __launch_bounds__(kQThreads) quantize_kernel(const uint16_t* __restrict__ x, int ldx, int K, uint8_t* __restrict__ q,
                                                             int ldq, float* __restrict__ u, int ncap, const int* n_live) {
    ptx::pdl_trigger();
    ptx::pdl_wait();
    const int n = n_live ? min(ncap, *n_live) : ncap;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= n) return;
    const uint16_t* xr = x + static_cast<size_t>(r) * ldx;
    const int t = static_cast<int>(threadIdx.x), nch = K >> 3;
    float v[J][8];
#pragma unroll
    for (int j = 0; j < J; ++j) {
        const int c = j * kQThreads + t;
        uint4 w = make_uint4(0, 0, 0, 0);
        if (c < nch) w = *reinterpret_cast<const uint4*>(xr + 8 * c);
        const uint32_t p[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (F16) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p[i]));
                v[j][2 * i] = f.x, v[j][2 * i + 1] = f.y;
            } else {
                v[j][2 * i] = __uint_as_float(p[i] << 16), v[j][2 * i + 1] = __uint_as_float(p[i] & 0xffff0000u);
            }
        }
    }
    a4::quantize_row<J, kQThreads>(v, K, q + static_cast<size_t>(r) * ldq, u + r);
}

template <bool F16>
cudaError_t quantize_j(const uint16_t* x, int ldx, int K, uint8_t* q, int ldq, float* u, int ncap, const int* n_live,
                       cudaStream_t s, bool pdl) {
    const int j = (K / 8 + kQThreads - 1) / kQThreads;
    switch (j) {
    case 1: return prodcore::launch(quantize_kernel<1, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 2: return prodcore::launch(quantize_kernel<2, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 3: return prodcore::launch(quantize_kernel<3, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    case 4: return prodcore::launch(quantize_kernel<4, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    default: return prodcore::launch(quantize_kernel<6, F16>, ncap, kQThreads, 0, s, pdl, x, ldx, K, q, ldq, u, ncap, n_live);
    }
}

}  // namespace

cudaError_t prod_a4_quantize(bool f16, const uint16_t* x, int ldx, int K, uint8_t* q, int ldq, float* u, int ncap,
                             const int* n_live, cudaStream_t stream, bool pdl) {
    if (!x || !q || !u || ncap < 1 || K < 256 || K % 256 || K > 12288 || ldx < K || ldx % 8 || ldq < a4_row_bytes(K) || ldq % 16)
        return cudaErrorInvalidValue;
    return f16 ? quantize_j<true>(x, ldx, K, q, ldq, u, ncap, n_live, stream, pdl)
               : quantize_j<false>(x, ldx, K, q, ldq, u, ncap, n_live, stream, pdl);
}

}  // namespace fp4::kern
