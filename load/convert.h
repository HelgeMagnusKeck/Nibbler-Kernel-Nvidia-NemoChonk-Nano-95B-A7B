// convert.h - a piece of a tensor as the load's conversion kernels (nano/convert.cu) take it. Plain types only: C++23
// host code and CUDA files include it.
#pragma once

#include <cstdint>

namespace fp4::load {

enum PieceLayout : uint32_t {
    kAsStored = 0,    // dst[b] = tensor byte b
    kFp4Codes = 1,    // codes [R][K/2] -> fragment order
    kFp4Scales = 2,   // scales [R][K/16] -> scales in fragment order
};

// One piece: the part of one tensor that lies in one read block. 32 bytes; the table lives in mapped memory.
struct GpuPiece {
    uint64_t dst;     // device address of the tensor's destination (its byte 0, whatever the layout)
    uint64_t tofs;    // tensor-relative byte of the piece's first byte (a multiple of 4)
    uint32_t src;     // offset of that byte in the block
    uint32_t bytes;   // a multiple of 4
    uint32_t layout;  // PieceLayout
    uint32_t cols;    // K (columns of the matrix) for the FP4 layouts
};
static_assert(sizeof(GpuPiece) == 32);

}  // namespace fp4::load
