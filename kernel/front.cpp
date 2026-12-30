// front.cpp - the model's text side for the server (front.h).
#include "kernel/front.h"

#include <algorithm>
#include <charconv>
#include <deque>
#include <format>

#include "chat/parser.h"

namespace nano5 {

using namespace nibbler;
namespace chat = fp4::chat;
namespace text = fp4::text;
namespace tk = fp4::text::tekken;

namespace {

constexpr std::string_view kModelId = "mistral-5-nano";
constexpr int32_t kEnds[] = {tk::kEos};
constexpr std::string_view kEfforts[] = {"low", "high", "max"};

// Turns the kernel's own reply events into the server's.
class NanoParser final : public Parser {
public:
    NanoParser(const text::Tokenizer& tokenizer, const NanoPrompt& prompt)
        : parser_(tokenizer), prompt_(prompt), opening_(prompt.opening), place_(fp4::call_place_start(prompt.tokens)) {
        parser_.reset(false, prompt.rendered.tools, prompt.strange_calls, prompt.calls_in_thinking());
    }
    bool push(int32_t id, std::vector<Event>& events) override {
        kept_.clear();
        open(events);
        if (std::exchange(held_, false)) read_kept(kCallOpen, events);
        if (prompt_.one_call && id == kCallOpen) {
            // A call is open: this would begin a second one, so the first is over, and the reply with it.
            if (parser_.call_open()) {
                parser_.finish(chat::EndReason::stop, own_);
                take(events);
                return true;
            }
            // After a call that became text it begins the first one. It waits for the next token: a reply that ends
            // here has no call without a name.
            if (fp4::second_call(place_, id)) {
                held_ = true;
                return false;
            }
        }
        const bool over = parser_.push(id, own_);
        place_ = fp4::call_place(place_, id, prompt_.calls_in_thinking());
        take(events);
        return over;
    }
    void finish(std::vector<Event>& events) override {
        kept_.clear();
        open(events);
        held_ = false;
        parser_.finish(prompt_.ended_at_call ? chat::EndReason::stop : chat::EndReason::length, own_);
        take(events);
    }
    bool thinking() const override { return parser_.in_thinking(); }

private:
    // The opening stands at the end of the prompt, but the call it opens belongs to the reply.
    void open(std::vector<Event>& events) {
        for (const int32_t id : opening_) read_kept(id, events);
        opening_.clear();
    }
    // A token before the one that was pushed: the next one takes its texts away.
    void read_kept(int32_t id, std::vector<Event>& events) {
        parser_.push(id, own_);
        for (chat::Event& e : own_) {
            e.text = kept_.emplace_back(e.text);
            e.name = kept_.emplace_back(e.name);
            e.raw = kept_.emplace_back(e.raw);
        }
        place_ = fp4::call_place(place_, id, prompt_.calls_in_thinking());
        take(events);
    }
    void take(std::vector<Event>& events) {
        for (const chat::Event& e : own_) {
            Event out{.text = e.text, .name = e.name, .raw = e.raw, .call = e.call, .complete = e.complete};
            switch (e.kind) {
            case chat::EventKind::reasoning: out.kind = EventKind::reasoning; break;
            case chat::EventKind::content: out.kind = EventKind::content; break;
            case chat::EventKind::tool_start:
                out.kind = EventKind::tool_start, out.name = e.text, out.text = {};
                break;
            case chat::EventKind::tool_args: out.kind = EventKind::tool_args; break;
            case chat::EventKind::tool_end:
                out.kind = EventKind::tool_end;
                // The parser has it for a call that broke off only. The server shows it where the arguments are no object.
                if (e.raw.empty()) out.raw = kept_.emplace_back(std::format("[TOOL_CALLS]{}[ARGS]{}", e.name, e.text));
                break;
            case chat::EventKind::end: continue;   // the server knows from push()
            }
            events.push_back(out);
        }
        own_.clear();
    }

    chat::Parser parser_;
    const NanoPrompt& prompt_;
    std::vector<int32_t> opening_;
    fp4::CallPlace place_;   // as the engine follows it
    bool held_ = false;      // a [TOOL_CALLS] that waits for the next token
    std::vector<chat::Event> own_;
    std::deque<std::string> kept_;
};

// The text of a request's `prediction`: a string, or a list of text parts. It changes the speed only, so a form that is
// not known is none.
std::string prediction_of(const json::Value& request) {
    const json::Value& p = request["prediction"];
    const auto is = [](const json::Value& v, std::string_view word) { return v.is_null() || v.as_string() == word; };
    if (!is(p["type"], "content")) return {};
    const json::Value& content = p["content"];
    if (content.is_string()) return std::string(content.as_string());
    std::string s;
    for (const json::Value& part : content.items())
        if (is(part["type"], "text")) s += part["text"].as_string();
    return s;
}

// The place in the request's list a part names: {"image_url": {"url": "media:3"}} is 3.
Result<const Media*> source_of(const chat::Media& part, std::span<const Media* const> list) {
    const std::string_view url = part.value["image_url"]["url"].as_string();
    constexpr std::string_view kStart = "media:";
    size_t n = 0;
    const char* end = url.data() + url.size();
    const char* from = url.data() + std::min(url.size(), kStart.size());
    const auto r = std::from_chars(from, end, n);
    if (!url.starts_with(kStart) || r.ec != std::errc() || r.ptr != end || n >= list.size() || !list[n])
        return fail("'{}{}' is not one of the {} pictures that came with the request", url.substr(0, 24),
                    url.size() > 24 ? "..." : "", list.size());
    if (list[n]->kind != MediaKind::picture) return fail("{} is a video, not a picture", url);
    return list[n];
}

}  // namespace

Result<std::unique_ptr<NanoFront>> NanoFront::open(const Start& start, int32_t max_context) {
    const std::string_view folder = start.folder;
    std::unique_ptr<NanoFront> f(new NanoFront);
    std::string error;
    if (!f->tokenizer_.load(folder, &error)) return fail("the tokenizer in {}: {}", folder, error);
    const auto vision = vision_settings(*start.options);
    if (!vision) return std::unexpected(vision.error());
    f->vision_ = *vision;
    f->encoder_ = std::make_unique<chat::Encoder>(f->tokenizer_);
    f->tokenizer_.encode(chat::kWrapUpText, f->wrap_up_);
    f->wrap_up_.push_back(kThinkClose);
    f->strange_calls_are_text_ = start.options->flag("unknown-calls-as-text");
    f->facts_ = {
        .model_id = kModelId,
        .vocab = f->tokenizer_.vocab_size(),
        .max_context = max_context,
        .end_ids = kEnds,
        .think_open = kThinkOpen,
        .think_close = kThinkClose,
        .wrap_up = f->wrap_up_,
        .efforts = kEfforts,
        .sampling = {.temperature = 1.0f, .top_p = 1.0f, .min_p = 0.005f, .top_k = 0},
        .calls = {.open = kCallOpen, .after_name = "[ARGS]", .arguments = CallFormat::Arguments::json},
    };
    return f;
}

Result<std::unique_ptr<Prompt>> NanoFront::chat(std::string_view request, const RenderOptions& options) const {
    auto p = std::make_unique<NanoPrompt>();
    p->chat = true;
    p->request = request;
    if (!p->document.parse(p->request))
        return fail("the request is not JSON: {}", json::message(p->document.error().code));
    std::string error;
    chat::Prompt& r = p->rendered;
    if (!encoder_->encode(p->document.root(), r, &error,
                          {.want_text = options.want_text, .add_generation_prompt = options.open_reply}))
        return fail("{}", error);
    NIBBLER_TRY(add_pictures(options.media, *p));
    p->tokens = std::move(r.ids);
    p->effort = chat::effort_name(r.effort);
    p->text = r.text;
    p->forced_call = r.tool_choice == chat::ToolChoice::required || r.tool_choice == chat::ToolChoice::named;
    p->one_call = !r.tools.empty() && (r.tool_choice == chat::ToolChoice::named ||
                                       (p->document.root()["parallel_tool_calls"].is_bool() &&
                                        !p->document.root()["parallel_tool_calls"].as_bool()));
    // A call to a function nobody offered stays a call when it has a name (an agent answers "no such tool" and the model
    // corrects itself); without any tools, or when the user wants it so, it is text.
    if (!r.tools.empty() && !strange_calls_are_text_) p->strange_calls = chat::Unknown::name_like;
    if (options.open_reply) {
        // The model opens its thinking itself, also before a call that is demanded. At the lowest effort a call to a tool
        // that is known already stands at the prompt's end, and the model writes the arguments at once. At the others it
        // would write its thinking into them, unless a grammar keeps it out.
        const bool at_once = p->forced_call && !r.forced_tool.empty() &&
                             (r.effort <= chat::Effort::low || options.grammar_writes_calls);
        p->may_think = !at_once;
        if (p->forced_call && !options.grammar_writes_calls) {
            chat::Encoder::forced_opening_ids(tokenizer_, r.forced_tool, at_once ? p->opening : p->call_later);
            p->tokens.insert(p->tokens.end(), p->opening.begin(), p->opening.end());
            p->after_thinking = p->call_later;
        }
    }
    p->ids = p->tokens;
    if (const std::string s = prediction_of(p->document.root()); !s.empty()) tokenizer_.encode(s, p->prediction);
    return p;
}

Result<> NanoFront::add_pictures(std::span<const Media* const> list, NanoPrompt& p) const {
    chat::Prompt& r = p.rendered;
    if (r.media.empty()) return {};
    if (!vision_.on) return fail("pictures are off: the model was loaded without its image encoder (--no-vision)");
    std::vector<chat::MediaShape> shapes;
    for (const chat::Media& part : r.media) {
        PromptPicture& m = p.pictures.emplace_back();
        m.name = std::format("image {} of the request", p.pictures.size());
        if (part.kind != chat::MediaKind::image) return fail("the model reads pictures, not videos");
        const auto source = source_of(part, list);
        if (!source) return fail_with(m.name, source.error());
        m.source = *source;
        const auto plan = fp4::media::plan_pixtral(m.source->width, m.source->height, vision_.image_size);
        if (!plan) return fail_with(m.name, plan.error());
        m.plan = *plan;
        shapes.push_back({1, m.plan.grid.h / 2, m.plan.grid.w / 2, {}});
    }
    std::string error;
    if (!chat::expand_media(r, shapes, tokenizer_, p.spans, &error)) return fail(Fault::broken, "{}", error);
    return {};
}

Result<std::unique_ptr<Prompt>> NanoFront::plain(std::vector<int32_t> tokens) const {
    if (tokens.empty()) return fail("the prompt is empty");
    for (const int32_t id : tokens)
        if (id < 0 || id >= tokenizer_.vocab_size())
            return fail("{} is not a token: 0 to {} are", id, tokenizer_.vocab_size() - 1);
    auto p = std::make_unique<NanoPrompt>();
    p->tokens = std::move(tokens);
    p->ids = p->tokens;
    return p;
}

// Every text the model was trained on begins with <s>.
Result<std::unique_ptr<Prompt>> NanoFront::prompt(std::string_view text, bool special) const {
    std::vector<int32_t> ids;
    encode(text, special, ids);
    if (ids.empty()) return fail("the prompt is empty");
    if (ids.front() != tk::kBos) ids.insert(ids.begin(), tk::kBos);
    return plain(std::move(ids));
}
Result<std::unique_ptr<Prompt>> NanoFront::prompt(std::span<const int32_t> ids) const {
    return plain({ids.begin(), ids.end()});
}

std::unique_ptr<Parser> NanoFront::parser(const Prompt& prompt) const {
    return std::make_unique<NanoParser>(tokenizer_, static_cast<const NanoPrompt&>(prompt));
}

void NanoFront::encode(std::string_view text, bool special, std::vector<int32_t>& ids) const {
    if (special) tokenizer_.encode_with_special(text, ids);
    else tokenizer_.encode(text, ids);
}

}  // namespace nano5
