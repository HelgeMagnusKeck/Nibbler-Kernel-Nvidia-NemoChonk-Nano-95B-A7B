// loader.h - the words a load is planned in: where the tensors go (regions), and what is read from the disk for them
// (chunks of a file, and the pieces of tensors in each). The plan and the load themselves are nano/weights.cpp.
#pragma once

#include <cstdint>
#include <string>

namespace fp4::load {

enum class Where : uint8_t { device, mapped, skip };
enum class Layout : uint8_t { as_stored, fp4_codes, fp4_scales };

// A destination: one piece of the device block, or one mapped allocation.
struct Region {
    std::string tag;
    Where where = Where::device;
    uint64_t bytes = 0;
    void* ptr = nullptr;    // after load: device address (mapped: the device-side pointer)
    void* host = nullptr;   // after load, mapped only: CPU address
};

// Where one tensor goes.
struct Placed {
    uint32_t region = 0;
    uint64_t offset = 0;      // of the tensor's byte 0 (any layout) in its region
    Where where = Where::skip;
    Layout layout = Layout::as_stored;
    uint32_t cols = 0;        // K for the FP4 layouts
};

struct Chunk {
    uint32_t file = 0;        // index into LoadPlan::files()
    uint64_t offset = 0;      // multiple of 4096
    uint32_t bytes = 0;       // multiple of 4096, <= block_bytes
    uint32_t need = 0;        // bytes that must arrive (the last needed byte, relative to offset)
    uint32_t first_piece = 0, pieces = 0;
};

struct Piece {
    uint32_t region = 0;
    uint64_t dst_offset = 0;  // the tensor's byte 0 in the region
    uint64_t tofs = 0;        // tensor-relative first byte
    uint32_t src = 0;         // offset in the chunk
    uint32_t bytes = 0;
    Layout layout = Layout::as_stored;
    uint32_t cols = 0;
};

}  // namespace fp4::load
