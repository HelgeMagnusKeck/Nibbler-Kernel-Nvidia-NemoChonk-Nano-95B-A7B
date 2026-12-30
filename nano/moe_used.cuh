// moe_used.cuh - what the first product of a prompt chunk's experts tells the second about h (MoeGroup::used, hsize): the
// hidden units in use and how large each pair's h is. Both are sums of the products' jobs over parts of the rows, so they
// are whole numbers: their order changes nothing.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "kern/prod/ptx.cuh"
#include "nano/dims.h"

namespace fp4::nano::k {

// A block's part of hsize is k^2 in 64ths, rounded up, k its first term's scale. An E4M3 scale is at most 448 (the
// quantizer saturates there; the second term, what the first one leaves, is not part of the sum), so a row's 256 blocks
// stay below 2^32.
inline constexpr float kSizeUnit = 64.f;
static_assert(448ull * 448 * 64 * (kExpertHidden / 16) < (1ull << 32));

// Two blocks' scale bytes -> the part of each.
__device__ __forceinline__ uint2 block_sizes2(uint32_t scales) {
    const uint32_t f = kern::ptx::e4m3x2_to_f16x2(scales);
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&f));
    return make_uint2(__float2uint_ru(v.x * v.x * kSizeUnit), __float2uint_ru(v.y * v.y * kSizeUnit));
}
// Four blocks' scale bytes -> their parts added up.
__device__ __forceinline__ uint32_t block_sizes(uint32_t scales) {
    const uint2 a = block_sizes2(scales), b = block_sizes2(scales >> 16);
    return a.x + a.y + b.x + b.y;
}
// Eight E2M1 codes (or two terms' codes, one OR the other) -> a bit for each that is neither 0 nor -0.
__device__ __forceinline__ uint32_t code_bits(uint32_t c) {
    uint32_t x = c & 0x77777777u;
    x = (x | x >> 1 | x >> 2) & 0x11111111u;
    x = (x | x >> 3) & 0x03030303u;
    x = (x | x >> 6) & 0x000F000Fu;
    return (x | x >> 12) & 0xFFu;
}

}  // namespace fp4::nano::k
