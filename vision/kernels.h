// kernels.h - the matrix product of the picture encoder (gemm.cu). Plain C++ without <expected> (the .cu files include
// it); BF16 data is passed as uint16_t. The encoder's other kernels are in pixtral_kernels.h.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::vision::kern {

using bf16_t = uint16_t;

// What a product writes: y = x . w^T + bias in BF16, the same through GELU (tanh form, gelu_pytorch_tanh), in
// float32, or added to float32 y (the residual). The bias is BF16 for the BF16 forms, float32 for the others.
enum class GemmOut : uint8_t { bf16, bf16_gelu, f32, f32_add };

// y[n][m] = x[n][k] . w[m][k]^T + bias[m] as `out` says, on BF16 tensor cores with float32 sums (gemm.cu). Any
// n >= 1; k % 8 == 0 and m % 8 == 0; x and w 16-byte aligned, rows contiguous.
cudaError_t gemm(const bf16_t* x, int n, int k, const bf16_t* w, int m, const void* bias, void* y, GemmOut out,
                 cudaStream_t s);

}  // namespace fp4::vision::kern
