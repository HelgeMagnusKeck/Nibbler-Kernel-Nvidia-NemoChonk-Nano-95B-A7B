// moe_sum.h - prompt chunks with prompt_moe4 and moe_sparse: the routed experts' w2 products whose outputs are added up
// in the L2 cache, so that they never go to memory: per row one line of whole numbers in 16 bits (the slab, 12.6 MB for
// 8,192 rows) takes the weighted outputs of its ten experts, in any order and with the same bits. Plain types: included
// by host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "nano/dims.h"
#include "nano/moe_decode.h"
#include "nano/moe_prompt.h"

namespace fp4::nano::k {

// A row's sums count in steps of its own; zero: what stands in a word whose sum is 0.
struct SumStep {
    float step, zero;
};
// A pair of row and expert, by the grouping's slot: the row, in the upper 16 bits how many steps the pair's part of a
// word is wide; the pair's weight over that width.
struct SumSlot {
    uint32_t row;
    float w;
};

// Where a chunk's sums and their plan lie in one piece of device memory (moe_sum_bytes, 256-byte aligned).
struct MoeSum {
    uint16_t* slab;      // [rows][768]
    SumStep* step;       // [rows]
    SumSlot* tw;         // [rows x 10]
    void* pairs;         // [rows x 10] 8 bytes by pair: what it may add at most, its slot
    int* next;           // the jobs claimed so far
};
size_t moe_sum_bytes(int rows);
MoeSum moe_sum(void* base, int rows);

// len[e] = the length (f32, with scale2) of the longest of w2's 768 rows, for experts 0 .. n - 1 in the unit-major
// layout (moe_sparse.h). Once at load.
cudaError_t experts_w2_lengths(const ExpertSet& e, int n, float* len, cudaStream_t s);

// After moe_group_build and w1 (moe_prompt.h experts_w1_grouped_a4q, which also fills g.used and g.hsize) of n rows: the
// slab's words are
//   sum over the row's pairs of  half + rint(half + w y / step) - half,   y = W2[e] h,
// with the products on the 4-bit tensor cores, both terms of h one after the other, steps chosen from the lengths of the
// pairs' h and e.w2len so that no word leaves 16 bits. wts [n][10] by pair. A row's words depend on its own pairs alone.
cudaError_t experts_w2_sum(const ExpertSet& e, const MoeGroup& g, const float* wts, int n, const uint8_t* hq, const MoeSum& m, cudaStream_t s);

}  // namespace fp4::nano::k
