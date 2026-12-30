// sample.h - which keys the prompt's selection (pick.cuh) looks at to guess a row's bound: one key out of every `stride`, at a
// place in its group that a fixed hash of the group's number picks. A key every `stride` would see a few phases only of
// text that repeats (logs, tables, lists: up to all rows' lists came out too short or too long). No state: a chunk may
// be cut anywhere. The guess decides the time, never the result.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace fp4::dsa {

// Rows of more than 3,072 keys are sampled. The number of keys at or above the kth best of a sample spreads by about
// stride x sqrt(k). The ranks make a list shorter than 2,048 or longer than a list may be (kCandCap) a matter of 1 row in
// 100,000 or fewer (3 in 100,000 at stride 64), whatever the keys are.
__host__ __device__ constexpr bool sampled(int pos) { return pos + 1 > 3072; }
__host__ __device__ constexpr int stride_of(int n) { return n <= 1 << 13 ? 8 : n <= 1 << 16 ? 16 : n <= 1 << 18 ? 32 : 64; }
__host__ __device__ constexpr int rank_of(int stride) { return stride == 8 ? 330 : stride == 16 ? 182 : stride == 32 ? 106 : 60; }
// The position of key j of a sample, in [j stride, (j + 1) stride); round 1: another sample, for the rows whose list did not fit.
__host__ __device__ constexpr int sample_at(int j, int stride, int round) {
    uint32_t x = ((uint32_t)j + (uint32_t)round * 0x5BD1E995u) * 0x9E3779B1u;
    x = (x ^ x >> 15) * 0x85EBCA77u;
    x = (x ^ x >> 13) * 0xC2B2AE3Du;
    return j * stride + (int)(x >> 16 & (uint32_t)(stride - 1));
}
// Sample keys of a row at `pos`.
__host__ __device__ constexpr int sample_keys(int pos, int stride, int round) {
    const int j = pos / stride;
    return j + (sample_at(j, stride, round) <= pos);
}

}   // namespace fp4::dsa
