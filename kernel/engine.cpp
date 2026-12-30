// engine.cpp - the engine for the server (engine.h): requests, replies and status in the interface's words.
#include "kernel/engine.h"

#include <algorithm>

#include "chat/parser.h"
#include "kernel/front.h"
#include "sdk/json/writer.h"
#include "sdk/nvidia/device.h"

namespace nano5 {

using namespace nibbler;

namespace {

constexpr int32_t kCloseThinking[] = {kThinkClose};

// The parser's verdict on a call's name, for the engine: a call that becomes text neither ends a reply that may have one
// call, nor the thinking it stands in. The engine keeps it until it is done with the request, so it has the names itself.
fp4::TextCall text_call(const NanoPrompt& p, const fp4::text::Tokenizer& tokenizer) {
    auto names = std::make_shared<std::vector<std::string>>();
    for (const fp4::chat::ToolSpec& t : p.rendered.tools) names->emplace_back(t.name);
    return [&tokenizer, names, unknown = p.strange_calls](std::span<const int32_t> name) {
        std::vector<fp4::chat::ToolSpec> tools(names->size());
        for (size_t i = 0; i < tools.size(); ++i) tools[i].name = (*names)[i];
        return fp4::chat::call_is_text(tokenizer, tools, unknown, name);
    };
}

// Hands one request's tokens on. It lives from submit() to the end of done(), which deletes it.
class Relay final : public fp4::Sink {
public:
    Relay(nibbler::Sink* to, CacheTrace* trace, std::atomic<bool>& failed, const NanoPrompt& prompt, const fp4::RequestSpec& s)
        : to_(to), trace_(trace), failed_(failed), prompt_(prompt), one_call_(s.one_call), think_calls_(s.think_calls), text_call_(s.text_call),
          at_(fp4::call_track_start(s.ids)) {}
    void progress(const fp4::Progress& p) override { to_->progress({p.total, p.cached, p.processed, p.ms}); }
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo> info) override {
        if (one_call_)
            for (size_t i = 0; i < ids.size(); ++i) {
                if (fp4::second_call(at_.at, ids[i])) {   // the engine ends with it: it is no part of the reply
                    prompt_.ended_at_call = true;
                    ++dropped_;
                    ids = ids.first(i), info = info.first(std::min(i, info.size()));
                    break;
                }
                fp4::call_step(at_, ids[i], think_calls_, text_call_);
            }
        if (ids.empty()) return;
        info_.resize(info.size());
        top_.resize(info.size() * fp4::kMaxTopLogprobs);
        for (size_t i = 0; i < info.size(); ++i) {
            const fp4::TokenInfo& from = info[i];
            NibAlternative* top = top_.data() + i * fp4::kMaxTopLogprobs;
            const auto n = static_cast<size_t>(from.n_top);
            for (size_t k = 0; k < n; ++k) top[k] = {from.top_ids[k], from.top_logprobs[k]};
            info_[i] = {from.logprob, {top, n}};
        }
        to_->tokens(ids, info_);
    }
    void done(fp4::Finish f) override {
        if (trace_) trace_->add(f);
        Finish out;
        switch (f.reason) {
        case fp4::FinishReason::stop: out.reason = FinishReason::stop; break;
        case fp4::FinishReason::length: out.reason = FinishReason::length; break;
        case fp4::FinishReason::cancelled: out.reason = FinishReason::cancelled; break;
        case fp4::FinishReason::error: out.reason = FinishReason::failed; break;
        }
        out.slot = f.slot;
        out.prompt_tokens = f.prompt_tokens, out.cached_tokens = f.cached_tokens;
        out.written = f.predicted_n - dropped_, out.decoded = f.decoded_n;
        out.drafted = f.draft_n, out.drafts_kept = f.draft_accepted, out.prediction_kept = f.prediction_accepted;
        out.prompt_ms = f.prompt_ms, out.write_ms = f.predicted_ms;
        if (f.error) out.error = f.error;
        // An error of the GPU stays: nothing runs in this context any more.
        if (f.reason == fp4::FinishReason::error && cudaStreamQuery(nullptr) != cudaSuccess) failed_ = true;
        to_->done(out);
        delete this;
    }

private:
    nibbler::Sink* to_;
    CacheTrace* trace_;
    std::atomic<bool>& failed_;
    const NanoPrompt& prompt_;
    bool one_call_, think_calls_;
    fp4::TextCall text_call_;
    fp4::CallTrack at_;   // where the reply stands, as the engine follows it
    int32_t dropped_ = 0;
    std::vector<TokenInfo> info_;
    std::vector<NibAlternative> top_;
};

class NanoEngine final : public Engine {
public:
    NanoEngine(std::unique_ptr<fp4::Engine> e, const NanoFront& front, std::unique_ptr<Vision> vision,
               std::unique_ptr<CacheTrace> trace, std::unique_ptr<fp4::LogTo> log)
        : log_(std::move(log)), trace_(std::move(trace)), vision_(std::move(vision)), front_(front), e_(std::move(e)) {}

    Result<> prepare(Prompt& prompt, bool cache) override {
        auto& p = static_cast<NanoPrompt&>(prompt);
        if (p.spans.empty()) return {};
        if (!vision_) return fail("pictures are off: the model was loaded without its image encoder (--no-vision)");
        return vision_->prepare(p, cache);
    }

    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        if (failed_) return fail(Fault::broken, "the engine has stopped after an error of the GPU: load the model again");
        const auto& p = static_cast<const NanoPrompt&>(*r.prompt);
        std::vector<int32_t> ids;
        std::vector<fp4::chat::Segment> segments;
        fp4::RequestSpec s;
        s.ids = p.tokens;
        s.segments = p.rendered.segments;
        if (!r.more.empty()) {
            ids.reserve(p.tokens.size() + r.more.size());
            ids = p.tokens;
            ids.insert(ids.end(), r.more.begin(), r.more.end());
            s.ids = ids;
            if (!p.rendered.segments.empty()) {   // what has been written is a segment of its own
                segments = p.rendered.segments;
                fp4::chat::Segment tail;
                tail.token_begin = static_cast<uint32_t>(p.tokens.size()), tail.token_end = static_cast<uint32_t>(ids.size());
                tail.text_begin = tail.text_end = segments.back().text_end;
                segments.push_back(tail);
                s.segments = segments;
            }
        }
        if (!p.spans.empty()) {
            if (!p.rows_from) return fail(Fault::broken, "the request's pictures were not read: prepare() comes before submit()");
            if (!vision_ || !vision_->prepared(p))
                return fail(Fault::busy, "the model was loaded again while the request's pictures were read: send it again");
            s.media = p.rows;
        }
        s.sampling = {.temperature = r.sampling.temperature, .top_p = r.sampling.top_p, .min_p = r.sampling.min_p,
                      .top_k = r.sampling.top_k, .seed = r.sampling.seed,
                      .pen = {r.sampling.presence, r.sampling.frequency, r.sampling.repetition, r.sampling.last_n}};
        s.max_tokens = r.max_tokens;
        s.stop_ids = r.stop_ids;
        s.top_logprobs = r.top_logprobs;
        const std::vector<int32_t> after(p.after_thinking.begin(), p.after_thinking.end());
        if (p.may_think && r.more.empty()) {
            s.think.thinking = true;
            s.think.budget = r.think_budget;
            // without room for the sentence the thinking just ends; the model's own opening token takes one place more
            const std::span<const int32_t> wrap_up = front_.facts().wrap_up;
            const bool fits = r.think_budget + static_cast<int64_t>(wrap_up.size()) + 1 < r.max_tokens;
            s.think.wrap = fits ? wrap_up : kCloseThinking;
            s.think.close = kCloseThinking;
            s.think.loop_tokens = r.think_loop;
            s.think.after = after;
        }
        s.cache_salt = r.cache_salt;
        s.cache_prompt = r.cache;
        s.prediction = p.prediction.empty() ? r.prediction : p.prediction;
        s.one_call = r.one_call;
        s.think_calls = !p.chat || p.calls_in_thinking();
        if (p.chat) s.text_call = text_call(p, front_.tokenizer());
        s.grammar = r.grammar, s.grammar_start = r.grammar_start, s.grammar_trigger = r.grammar_trigger;
        p.ended_at_call = false;
        auto relay = std::make_unique<Relay>(sink, trace_.get(), failed_, p, s);
        auto id = e_->submit(s, relay.get());
        if (id) relay.release();   // NOLINT: done() deletes it
        return id;
    }

    void cancel(uint64_t request) override { e_->cancel(request); }

    Status status() const override {
        const fp4::StatusSnapshot from = e_->status();
        Status s;
        s.failed = failed_;
        s.rounds = from.round, s.context = from.n_ctx, s.queued = from.queued;
        s.slots.resize(static_cast<size_t>(from.total_slots));
        for (size_t i = 0; i < s.slots.size(); ++i) {
            const fp4::SlotStatus& f = from.slots[i];
            Slot& t = s.slots[i];
            t.state = f.state == fp4::SlotState::idle      ? SlotState::idle
                      : f.state == fp4::SlotState::prefill ? SlotState::reading
                                                           : SlotState::writing;
            t.request = f.request;
            t.prompt_tokens = f.prompt_tokens, t.read = f.prefill_done, t.cached = f.reused;
            t.written = f.generated, t.max_tokens = f.max_tokens, t.context_used = f.ctx_used;
            t.drafted = f.drafts_offered, t.drafts_kept = f.drafts_accepted;
            t.first_token_s = f.ttft_s, t.prompt_ms = f.prompt_ms, t.tokens_per_s = f.tok_s;
            t.read_ms = f.read_ms, t.tokens_per_round = f.draft_len;
        }
        const fp4::CacheStatus& c = from.cache;
        s.conversations = c.conversations;
        s.lookups = c.lookups, s.hits = c.hits, s.tokens_reused = c.tokens_reused, s.evictions = c.evictions;
        return s;
    }

    std::string extras() const override {
        const fp4::StatusSnapshot s = e_->status();
        const fp4::CacheStatus& c = s.cache;
        std::string out(4096, '\0');
        json::Writer w(out.data(), out.size());
        w.begin_object();
        w.key("cache").begin_object();
        w.key("conversations").integer(c.conversations).key("idle").integer(c.idle);
        w.key("snapshots_used").integer(c.snapshots_used).key("snapshots").integer(c.snapshots);
        w.key("snapshots_taken").integer(c.snapshots_taken).key("snapshots_thinned").integer(c.snapshots_thinned);
        w.key("snapshots_dropped").integer(c.snapshots_dropped);
        w.key("takeovers").integer(c.takeovers).key("forks").integer(c.forks);
        w.key("evictions_snapshots").integer(c.evictions_snapshots).key("evictions_pages").integer(c.evictions_pages);
        w.key("evictions_branched").integer(c.evictions_branched);
        w.key("divergences").integer(c.divergences).key("divergence_tokens_lost").integer(c.divergence_tokens_lost);
        w.end_object();
        w.key("read_ahead").begin_object();
        w.key("reads").integer(c.ahead_reads).key("tokens").integer(c.ahead_tokens).key("hits").integer(c.ahead_hits);
        w.key("used").integer(c.ahead_used).key("cancelled").integer(c.ahead_cancelled);
        w.key("dropped").integer(c.ahead_dropped).key("ms").number(c.ahead_ms);
        w.end_object();
        if (vision_) add_vision(w);
        w.end_object();
        out.resize(w.ok() ? w.size() : 0);
        return out.empty() ? "{}" : out;
    }

private:
    void add_vision(json::Writer& w) const {
        const VisionStats s = vision_->stats();
        w.key("vision").begin_object().key("tower").string(vision_->description());
        w.key("prompts").unsigned_integer(s.prompts).key("pictures").unsigned_integer(s.pictures);
        w.key("cache_hits").unsigned_integer(s.hits).key("cache_misses").unsigned_integer(s.misses);
        w.key("evictions").unsigned_integer(s.evictions).key("cache_full").unsigned_integer(s.full);
        w.key("tower_calls").unsigned_integer(s.encoder_calls).key("tower_rows").unsigned_integer(s.encoder_rows);
        w.key("tower_ms").number(s.encoder_ms).key("read_ms").number(s.read_ms);
        w.key("cache_entries").unsigned_integer(s.entries).key("cache_rows").unsigned_integer(s.rows_cached);
        w.key("rows_in_use").unsigned_integer(s.rows_used).key("rows_capacity").unsigned_integer(s.rows);
        w.end_object();
    }

    std::unique_ptr<fp4::LogTo> log_;      // goes last: the engine's end has lines too
    std::unique_ptr<CacheTrace> trace_;    // these two go after the engine, which still ends its requests
    std::unique_ptr<Vision> vision_;       // and reads the pictures' rows
    const NanoFront& front_;
    std::atomic<bool> failed_ = false;
    std::unique_ptr<fp4::Engine> e_;
};

}  // namespace

Result<std::unique_ptr<Engine>> open_engine(fp4::nano::EngineOptions settings, const Front& front, std::unique_ptr<Vision> vision,
                                            std::unique_ptr<CacheTrace> trace, std::unique_ptr<fp4::LogTo> log) {
    const auto& own = static_cast<const NanoFront&>(front);
    settings.tokenizer = &own.tokenizer();   // for the forms of the prompt's text a reply may copy
    auto e = fp4::nano::open_engine(settings);
    if (!e) return std::unexpected(e.error());
    return std::make_unique<NanoEngine>(std::move(*e), own, std::move(vision), std::move(trace), std::move(log));
}

}  // namespace nano5
