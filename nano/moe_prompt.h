// moe_prompt.h - the routed experts of a prompt chunk without the host: the router's choice stays on the device, one
// kernel groups the (row, rank) pairs by expert (counts, column tiles, slots), and the w1 and w2 products of all
// experts run as tensor-core tiles (kern/prod tile_core.cuh) with the squared ReLU in w1's epilogue. Every value has
// the bits of kern::prod_rows on that expert alone (and so of the decode path, moe_decode.h): same K-plans, same tile
// sums, same epilogue (act.cuh). Plain types: included by host C++ and CUDA.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "nano/dims.h"
#include "nano/moe_decode.h"

namespace fp4::nano::k {

// Columns (pairs) per expert tile of the grouped products.
inline constexpr int kGroupCols = 32;

// One column tile: columns n0 .. n0 + kGroupCols - 1 of expert e's pairs, which sit at slots base .. base + nend - 1.
struct ExpertTile {
    int e, n0, nend, base;
};

// Wide column tiles (kGroupCols2 pairs) of the same grouping: the A4 w1 of moe_sparse (experts_w1_grouped_a4q).
inline constexpr int kGroupCols2 = 64;
inline constexpr int kGroupColsW = 128;   // the widest: its w1 in moe_w1.cuh

// Device scratch of the grouping for up to `max_pairs` pairs (moe_group_bytes, 256-byte aligned base).
struct MoeGroup {
    ExpertTile* qt;   // [max tiles] experts ascending, column tiles ascending
    int* nq;          // [1] tiles in use
    int* qdone;       // [max tiles] w1 jobs finished per tile (fused form)
    int32_t* spair;   // [max_pairs] slot -> pair (row 10 + rank), grouped by expert
    ExpertTile* qt2;  // [max wide tiles] the same pairs in tiles of kGroupCols2 columns
    int* nq2;         // [1] wide tiles in use
    int32_t* sexp;    // [max_pairs] slot -> expert (moe_sparse's decode w2: an item per slot and chain)
    // For w1 on A4 rows; only moe_group_build writes these, not route_group
    ExpertTile* qtw;  // [max widest tiles] the same pairs in tiles of kGroupColsW columns
    int* nqw;         // [1] of them in use
    int* next;        // [2] w1's jobs claimed, CTAs done: zero outside of its launch
    // What that w1 (experts_w1_grouped_a4q) says of the h it writes, for moe_sum.h. The grouping sets
    // them to zero, w1 adds to them: once for each grouping.
    uint32_t* used;   // [512][kUsedWords] bit u % 32 of word u / 32: some pair of the expert has a code that is not zero
                      // at hidden unit u, in either term
    uint32_t* hsize;  // [max_pairs] by slot: the sum over h's 256 blocks of k^2 in 64ths, each rounded up, k = the E4M3
                      // scale of the block's first term (moe_used.cuh block_sizes)
};
inline constexpr int kUsedWords = kExpertHidden / 32;
size_t moe_group_bytes(int max_pairs);
MoeGroup moe_group(void* base, int max_pairs);

// ids [npairs] (device, 0..511) -> the groups: one CTA counts, scans and scatters.
// ord (decode with experts_host; nullptr: ascending): device [512], the experts in the order they are grouped, which is
// the order of the tiles, the slots and the products' work. No value depends on it: a pair's h and y depend on the pair
// alone, and the combine reads y by pair.
cudaError_t moe_group_build(const int32_t* ids, int npairs, const MoeGroup& g, cudaStream_t s, const uint16_t* ord = nullptr);
// Decode steps: route() and moe_group_build() of n rows in one launch, the same ids, weights and groups (the pairs
// inside an expert's range in an order of the atomics, as moe_group_build's). A CTA per row; the last one to finish
// groups. ticket: one device int, zero before the first launch; every launch leaves it zero (n = 1 needs none). x
// (optional, f32 [n][768]): also x16[r][c] = f16(bf16(x[r][c])), gather_f16(x, 768, 768, nullptr, n, x16)'s value.
cudaError_t route_group(const float* z, int n, const float* bias, int32_t* ids, float* wts, const MoeGroup& g, int* ticket, cudaStream_t s,
                        const float* x = nullptr, uint16_t* x16 = nullptr, const uint16_t* ord = nullptr);

// a16[slot][4096] = f16(sqrelu(W1[e] x[pair / 10])) for every slot; x f16 rows [npairs / 10][768].
cudaError_t experts_w1_grouped(const ExpertSet& e, const MoeGroup& g, const uint16_t* x, uint16_t* a16, cudaStream_t s);
// y16[pair][768] = bf16(W2[e] a16[slot]), by pair (row r's rank k at r 10 + k): the value the combine rounds y to
// (moe_combine16), so the same bits as decode's f32 y, half the bytes.
cudaError_t experts_w2_grouped(const ExpertSet& e, const MoeGroup& g, const uint16_t* a16, uint16_t* y16, cudaStream_t s);
// Both in one persistent kernel: the w2 jobs of a column tile follow its w1 jobs a few tiles later and wait for them,
// so the tile's h is still in L2 when w2 reads it. Same values as the two launches.
cudaError_t experts_grouped_fused(const ExpertSet& e, const MoeGroup& g, const uint16_t* x, uint16_t* a16, uint16_t* y16, cudaStream_t s);

// ---- Option prompt_moe4 (forward.h): the same products on activations as two NVFP4 terms (kern/prod kFP4x2: the
// weights as stored x term 0 + term 1 on mxf4nvf4). Not the bits of the decode path.
// A row of K values: per 64-value step 64 code bytes (lane t's 16 at 16 t: term 0's values 8t..8t+7 and 32+8t..39+8t,
// then term 1's), then per group of 4 steps 32 bytes of E4M3 block scales (step s: term 0's 4, term 1's 4).
inline constexpr int a4_row_bytes(int K) { return K + K / 8; }
inline constexpr int kA4X = a4_row_bytes(kLatent);          // 864: an expert input row
inline constexpr int kA4H = a4_row_bytes(kExpertHidden);    // 4,608: an expert hidden row (fits a16's 8,192 bytes)
// The unit of h: relu(16 tanh(.))^2 < 256, so 256 = 6 x 448 x unit puts every block scale inside E4M3.
inline constexpr float kA4UnitH = 256.f / 2688.f;

// x f32 rows [n][768] (the latent, read as bf16 like the f16 rows of the A16 path) -> A4 rows xq [n][kA4X] with one
// unit per row, xu[n] = amax / 2688 (each block scale is then at most 448).
cudaError_t experts_a4_x(const float* x, int n, uint8_t* xq, float* xu, cudaStream_t s);
cudaError_t experts_a4_x(const uint16_t* x, int n, uint8_t* xq, float* xu, cudaStream_t s);   // bf16 rows: the same codes
// experts_grouped_fused on A4 rows: w1 on xq (unit xu of the pair's row), its epilogue stages f16(sqrelu) of the job
// in shared memory and writes them as A4 rows hq [slot][kA4H] (unit kA4UnitH); w2 on hq; y16 as experts_grouped_fused.
cudaError_t experts_grouped_fused_a4(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint8_t* hq,
                                     uint16_t* y16, cudaStream_t s);
// w1 alone on A4 rows (prompt_moe4 with moe_sparse): a16[slot][4096] = f16(sqrelu(W1[e] xq x xu)), the h values
// experts_grouped_fused_a4 stages before it requantizes them; for moe_sparse.h's experts_w2_units16.
cudaError_t experts_w1_grouped_a4(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint16_t* a16, cudaStream_t s);
// The same w1 with experts_grouped_fused_a4's requantization: h as A4 rows hq [slot][kA4H] (unit kA4UnitH), the bits of
// the fused kernel's hq; for moe_sum.h. After moe_group_build. kW1Ring: one long kernel on the
// widest tiles (MoeGroup::qtw; moe_w1.cuh); kW1Wide: the plain tile kernel on qt2, the same bits, what the tests compare with.
inline constexpr int kW1Wide = 1, kW1Ring = 3;
cudaError_t experts_w1_grouped_a4q(const ExpertSet& e, const MoeGroup& g, const uint8_t* xq, const float* xu, uint8_t* hq, cudaStream_t s,
                                   int form = kW1Ring);

}  // namespace fp4::nano::k
