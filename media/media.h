// media.h - pictures as the model's encoder reads them: the size a picture is brought to, and the rows of 14 x 14 pixel
// patches cut from it. The pixels come decoded and upright from nibbler::Media (kernel/vision.cpp). A plan needs no
// pixels, so it also says how many tokens a picture takes. CPU only, any thread.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "names.h"

namespace fp4::media {

// 8-bit RGB, rows top to bottom, pixels interleaved R G B; upright and opaque.
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

// Patches along time (always 1), height and width.
struct Grid {
    int t = 0;
    int h = 0;
    int w = 0;
};

struct ImagePlan {
    Grid grid;
    int width = 0;    // the resized picture
    int height = 0;
    int64_t rows() const { return int64_t(grid.t) * grid.h * grid.w; }
};

struct Patches {
    std::unique_ptr<float[]> values;
    int64_t rows = 0;
    Grid grid;
    int width = 0;    // the resized picture
    int height = 0;
};

// Mistral 5's image input (mistral_common's ImageEncoder, the vision_encoder of params.json): the picture scaled
// down so its longer side is at most `image_size` (Python's round, half to even), then resized (cv2's bicubic,
// a = -0.75, in float) to whole 28-pixel cells; 14-pixel patches, CLIP mean and std, no temporal axis.
inline constexpr int kPixtralPatch = 14;
inline constexpr int kPixtralCell = 28;                                    // 2 x 2 patches: one LM row
inline constexpr int kPixtralRow = 3 * kPixtralPatch * kPixtralPatch;      // 588 floats per patch row
inline constexpr int kPixtralImageSize = 1540;                             // vision_encoder.image_size

// grid = {1, patch rows, patch columns} (both even); width, height: the resized picture (cells x 28).
Result<ImagePlan> plan_pixtral(int width, int height, int image_size = kPixtralImageSize);
// Rows of 588 float32 values [channel 3][y 14][x 14], one per patch in reading order (raster, not merge windows):
// at least plan.rows() x 588 floats.
Result<void> write_pixtral_patches(const Image& image, const ImagePlan& plan, std::span<float> out);
// plan_pixtral and write_pixtral_patches into a buffer of its own (588 per row).
Result<Patches> preprocess_pixtral(const Image& image, int image_size = kPixtralImageSize);
// The patch rows of the largest grid plan_pixtral makes for `image_size` (the encoder's workspace): the longer side
// rounds up to whole cells, so 1024 plans 37 cells (74 x 74 patches), not 1024 / 14 = 73 patches a side.
int64_t pixtral_max_patch_rows(int image_size = kPixtralImageSize);

}  // namespace fp4::media
