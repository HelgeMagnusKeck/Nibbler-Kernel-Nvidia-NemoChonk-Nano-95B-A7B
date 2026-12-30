// media.h - pictures in the prompt: the one [IMG] the encoder writes per picture, widened to the picture's rows as
// mistral-common does it in token space. Called once media/ knows every picture's grid.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "chat/chat.h"
#include "text/tokenizer.h"

namespace fp4::chat {

// What the media side found for one Prompt::media entry, in the merged grid (one encoder row per 2 x 2 patches).
struct MediaShape {
    int32_t groups = 1;                    // 1 for an image; a video's temporal groups (frame pairs)
    int32_t gh = 0, gw = 0;                // merged rows and columns of the image or of each group
    std::span<const std::string> stamps;   // a video: one timestamp text per group, "<0.5 seconds>"
};

// One picture after widening. Its encoder rows are gh * gw, row j at merged cell (j / gw, j % gw), at token
// cell + (j / gw) * (gw + 1) + j % gw: each row of cells is followed by [IMG_BREAK], the last by [IMG_END].
struct MediaSpan {
    uint32_t cell = 0;     // index of the first pad in Prompt::ids
    int32_t gh = 0, gw = 0;
    uint32_t media = 0;    // index in Prompt::media
    uint32_t group = 0;    // the frame group of a video; 0 for an image
};

// Widens every pad of `prompt` (as Encoder::encode left it: one pad per Prompt::media entry), with `shapes[k]` for
// `prompt.media[k]`:
// - an image's [IMG] becomes gh rows of gw [IMG] and a break ([IMG_BREAK], [IMG_END] after the last row);
// - videos are refused (Mistral 5 reads pictures only).
// The token offsets of `segments`, `turns` and `media[].token` (then the first pad) move with the added tokens; a
// widened marker stays one special segment. `text` and the byte offsets keep the marker form.
// `spans` gets one entry per image and per video group, in prompt order. False, with a sentence in *error and the
// prompt unchanged, when the shapes do not fit the prompt.
bool expand_media(Prompt& prompt, std::span<const MediaShape> shapes, const text::Tokenizer& tok,
                  std::vector<MediaSpan>& spans, std::string* error);

}  // namespace fp4::chat
