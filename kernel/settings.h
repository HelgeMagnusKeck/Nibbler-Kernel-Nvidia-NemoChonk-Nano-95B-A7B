// settings.h - this kernel's options (what --help lists), and the settings of the engine and the image encoder made from
// them.
#pragma once

#include "nano/engine.h"
#include "sdk/api/kernel.h"

namespace nano5 {

std::span<const nibbler::Option> options();

// The engine's settings for one start, all but the tokenizer. Fails with a sentence when values contradict each other or
// are out of range.
nibbler::Result<fp4::nano::EngineOptions> settings(const nibbler::Start& start);

inline constexpr int kRowWidth = 3072;   // values in what the image encoder gives the model per token

// What the options say about pictures.
struct VisionSettings {
    bool on = true;               // false: no encoder in memory, and pictures are refused
    int image_size = 0;           // the longer side a picture is scaled down to, in pixels
    int64_t cache_rows = 0;       // tokens of pictures the picture cache has room for
    int64_t patch_rows() const;   // the encoder's work memory: patches of the largest picture
};
nibbler::Result<VisionSettings> vision_settings(const nibbler::Options& options);

// The memory encoder and picture cache take; zeros when off. Reads the model's params.json.
struct VisionMemory {
    uint64_t device = 0, pinned = 0;
};
nibbler::Result<VisionMemory> vision_memory(std::string_view folder, const VisionSettings& settings);

}  // namespace nano5
