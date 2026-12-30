// vision.h - pictures on the engine's side: from a prompt's media to the rows the model reads at their tokens. The front
// has planned them and widened the prompt; prepare() reads the pixels, runs the image encoder for what the picture cache
// does not have, and leaves the rows with the prompt.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "kernel/front.h"
#include "kernel/settings.h"
#include "media/media.h"
#include "sdk/api/kernel.h"

namespace nano5 {

inline constexpr int64_t kRowBytes = int64_t{kRowWidth} * 2;   // one row in BF16

// The image encoder and the memory its rows go to. One thread uses it.
class PictureEncoder {
public:
    virtual ~PictureEncoder() = default;
    // The picture cache's memory, [rows()][kRowWidth] in BF16. It goes with this object.
    virtual uint16_t* memory() const = 0;
    virtual int64_t rows() const = 0;
    // How many patch rows the largest picture may have.
    virtual int64_t max_patch_rows() const = 0;
    // Encodes one picture from its patches (media.h) and writes its h / 2 * w / 2 rows to `out`, a place in memory().
    // They are complete when it returns.
    virtual nibbler::Result<> encode(const float* patches, const fp4::media::Grid& grid, uint16_t* out) = 0;
    virtual std::string describe() const = 0;   // for the log and the status
};

// The encoder on the GPU, on a stream of its own. Reads its weights from the model's folder.
nibbler::Result<std::unique_ptr<PictureEncoder>> open_encoder(const std::string& folder, const VisionSettings& settings);

// What a picture is cached by, here and in the conversation cache: its content and the size it is looked at.
uint64_t picture_key(uint64_t content, const fp4::media::Grid& grid);

struct VisionStats {
    uint64_t prompts = 0, pictures = 0;
    uint64_t hits = 0, misses = 0, evictions = 0, full = 0;      // of the cache; full: refused for want of room
    uint64_t encoder_calls = 0, encoder_rows = 0;
    double encoder_ms = 0, read_ms = 0;                          // read: decoding, resizing, cutting into patches
    uint64_t entries = 0, rows_cached = 0, rows_used = 0, rows = 0;   // used: cached or held by a prompt
};

class Vision {
public:
    explicit Vision(std::unique_ptr<PictureEncoder> encoder, nibbler::Turns* turns = nullptr);
    // No request may be running. Prompts may still be there; their rows are gone.
    ~Vision();
    Vision(const Vision&) = delete;
    Vision& operator=(const Vision&) = delete;

    // Gives `prompt` its rows (NanoPrompt::rows). `cache` false: the encoder runs for all of them and nothing is kept
    // beyond the prompt. Any thread; waits for the decoding and the encoder.
    nibbler::Result<> prepare(NanoPrompt& prompt, bool cache);
    // Whether prepare() of this object has given the prompt what it needs.
    bool prepared(const NanoPrompt& prompt) const;

    VisionStats stats() const;
    const std::string& description() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nano5
