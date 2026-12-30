// front.h - the model's text side for the server: its tokenizer and chat format behind the interface's Front.
#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "chat/chat.h"
#include "chat/media.h"
#include "chat/parser.h"
#include "kernel/settings.h"
#include "media/media.h"
#include "nano/engine_api.h"
#include "sdk/api/kernel.h"
#include "text/tokenizer.h"

namespace nano5 {

inline constexpr int32_t kThinkOpen = fp4::text::tekken::kThink, kThinkClose = fp4::text::tekken::kThinkEnd;
inline constexpr int32_t kCallOpen = fp4::text::tekken::kToolCalls;

// A picture of a prompt.
struct PromptPicture {
    std::string name;                      // for a sentence: "image 2 of the request"
    const nibbler::Media* source = nullptr;
    fp4::media::ImagePlan plan;
};

// A rendered prompt with what the parser and the engine want to know besides the tokens.
struct NanoPrompt final : nibbler::Prompt {
    std::string request;                 // the client's JSON; `document` and `rendered` point into it
    nibbler::json::Document document;
    fp4::chat::Prompt rendered;          // segments and tools
    std::vector<int32_t> tokens;         // the prompt, with the opening of a call to a tool that is known
    std::vector<int32_t> opening;        // that opening; empty: the prompt opens no call
    std::vector<int32_t> call_later;     // the opening of a demanded call that comes after the thinking
    bool chat = false;                   // false: a plain text
    bool forced_call = false;            // the request must be answered with a call
    bool one_call = false;               // and may have only one
    fp4::chat::Unknown strange_calls = fp4::chat::Unknown::text;   // what a call to a function nobody offered is
    std::vector<int32_t> prediction;     // the client's `prediction`: more text the reply may copy from
    // A [TOOL_CALLS] inside the thinking opens a call there. Not when a call is demanded: that comes in the answer.
    bool calls_in_thinking() const { return !forced_call && !rendered.tools.empty(); }

    // The pictures, and where in `tokens` each stands.
    std::vector<PromptPicture> pictures;
    std::vector<fp4::chat::MediaSpan> spans;
    // What Vision::prepare() made of them (vision.h): one entry per span, with a share in the memory it points to.
    std::vector<fp4::MediaRows> rows;
    std::shared_ptr<const void> rows_from;

    // The engine stopped where the model began a second call: the first is over as it stands, not cut off.
    mutable std::atomic<bool> ended_at_call = false;
};

class NanoFront final : public nibbler::Front {
public:
    static nibbler::Result<std::unique_ptr<NanoFront>> open(const nibbler::Start& start, int32_t max_context);

    const nibbler::Facts& facts() const override { return facts_; }
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> chat(std::string_view request,
                                                           const nibbler::RenderOptions&) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::string_view text, bool special) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::span<const int32_t> ids) const override;
    std::unique_ptr<nibbler::Parser> parser(const nibbler::Prompt& prompt) const override;
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override { return tokenizer_.token_bytes(id); }
    bool special(int32_t id) const override { return tokenizer_.is_special(id); }
    const fp4::text::Tokenizer& tokenizer() const { return tokenizer_; }

private:
    NanoFront() = default;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> plain(std::vector<int32_t> tokens) const;
    // Plans the prompt's pictures and gives each its place in the tokens.
    nibbler::Result<> add_pictures(std::span<const nibbler::Media* const> list, NanoPrompt& p) const;

    fp4::text::Tokenizer tokenizer_;
    std::unique_ptr<fp4::chat::Encoder> encoder_;
    std::vector<int32_t> wrap_up_;
    bool strange_calls_are_text_ = false;
    VisionSettings vision_;
    nibbler::Facts facts_;
};

}  // namespace nano5
