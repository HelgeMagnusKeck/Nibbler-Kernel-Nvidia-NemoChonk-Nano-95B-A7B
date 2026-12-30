// engine_api.h - the border of the engine (engine.h): what a request hands it, how the generated tokens come back (a
// Sink, called on the launch thread), and its status after each round. kernel/engine.cpp puts the server's interface in
// front of it; the test programs use it directly. Token ids are the model's (text/tokenizer.h text::tekken).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "chat/chat.h"
#include "names.h"

namespace nibbler {   // sdk/api/kernel.h
class Grammar;
enum class GrammarStart : int32_t;
}  // namespace nibbler

namespace fp4 {

// No exception crosses a component border: errors are fp4::Error (sdk/api/result.h; one sentence for a log or an HTTP
// 500) and Result<T> = std::expected<T, Error>.

// Names one submitted request for its whole life (queued, running, finished): unique per engine, never reused,
// never 0. The slot it runs in is SlotStatus's row index.
using SlotId = uint64_t;

struct Penalties {
    float presence = 0.0f;    // OpenAI presence_penalty
    float frequency = 0.0f;   // OpenAI frequency_penalty
    float repetition = 1.0f;  // repetition_penalty (1 = off)
    int32_t last_n = 64;      // window of earlier tokens the penalties look at
};

// The server always sends a seed: an unseeded request gets a random one. temperature 0 = greedy. top_k <= 0: every
// token.
struct Sampling {
    float temperature = 1.0f, top_p = 0.95f, min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    Penalties pen;
};

inline constexpr int kMaxTopLogprobs = 20;

// Per generated token, only when the request asked for logprobs (RequestSpec::top_logprobs >= 0): the natural
// log-probability of the written token and of the n_top most likely ones (most likely first, ties to the lower id), all
// from the f32 logits row before temperature and penalties.
struct TokenInfo {
    float logprob = 0.0f;
    int32_t n_top = 0;
    std::array<int32_t, kMaxTopLogprobs> top_ids{};
    std::array<float, kMaxTopLogprobs> top_logprobs{};
};

// The ends of the thinking that the server would otherwise make with a second pass. Only an engine whose
// Engine::think_control() is true reads it; the server stops and continues the request itself otherwise.
// Ids the engine writes on its own are delivered through Sink::tokens like generated ones (TokenInfo logprob 0,
// n_top 0), count against max_tokens and in Finish::predicted_n, and are read by the model before it goes on.
// "Inside the thinking": a Mistral prompt never ends inside it; the model opens it itself with [THINK] (34, at any
// effort, or not at all) and leaves it with [/THINK] (35) or, where a call may start there (RequestSpec::think_calls),
// [TOOL_CALLS] (9). The markers are not counted. The model may open it more than once: the counts go on over all its
// thinking.
struct ThinkControl {
    bool thinking = false;                // watch the thinking (the server sets it for every chat request it plans
                                          // an end for); false: nothing of this struct applies
    int32_t budget = 0;                   // > 0: after this many tokens inside the thinking the engine writes `wrap`;
                                          // thinking opened again after that is closed at once with `close`
    std::span<const int32_t> wrap;        // the wrap-up; ends with [/THINK]
    std::span<const int32_t> close;       // a bare [/THINK]: written in place of </s> (2) when the model writes it
                                          // inside the thinking (that </s> is not delivered), and after
                                          // `loop_tokens` equal tokens in a row inside the thinking
    int32_t loop_tokens = 0;              // > 0: the repeat limit
    std::span<const int32_t> after;       // written right after every [/THINK] (the model's, `wrap`'s or `close`'s).
                                          // The server sets [TOOL_CALLS] for tool_choice required among several
                                          // tools (the call follows the thinking), else leaves it empty
};

// One image, or one frame group of a video, in the prompt: the tower's rows that replace the pad tokens ids[cell ..
// cell + gh * gw - 1], row j at merged grid cell (j / gw, j % gw). An engine may refuse a request that has some.
struct MediaRows {
    int32_t cell = 0;                             // index of the first pad in RequestSpec::ids
    int32_t gh = 0, gw = 0;
    uint64_t key = 0;                             // a hash of the content and its preprocessing: equal keys = equal rows
                                                  // (the conversation cache's identity of these cells)
    const uint16_t* rows = nullptr;               // device memory, [gh * gw][width] BF16, complete (no work pending)
    std::shared_ptr<const void> owner;            // keeps `rows` alive: the engine holds it until the request is done
};

// Whether a call is text, as chat::Parser decides with the request's tools and rules (Parser::reset's `unknown`): asked
// with the ids written between the call's [TOOL_CALLS] and its [ARGS] when that [ARGS] arrives. True: the parser writes
// the call out as text and the reply stands again where it stood before that [TOOL_CALLS] (the answer or the thinking),
// so neither one_call's stop nor ThinkControl may go on reading it as a call. The engine calls it on its own thread and
// keeps a copy for as long as it holds the request.
using TextCall = std::function<bool(std::span<const int32_t> name)>;

// What the server hands the engine. The spans need to live only during submit(): the engine copies what it keeps.
struct RequestSpec {
    std::span<const int32_t> ids;                 // the whole prompt (chat/), forced call opening included
    std::span<const chat::Segment> segments;      // its segments (chat/; empty for a raw completion)
    Sampling sampling;
    int32_t max_tokens = 0;                       // > 0: the server has already fitted it into the context
    std::span<const int32_t> stop_ids;            // besides </s> (2), which always stops
    int32_t top_logprobs = -1;                    // < 0: no TokenInfo; 0..20: logprob plus that many alternatives
    ThinkControl think;                           // read only when Engine::think_control() is true
    // Images and video frame groups, ascending cell, not overlapping; empty: text only. With media, every pad in ids
    // must lie in one of them, and the prompt must end at least 4 tokens after the last; submit() refuses a list that
    // breaks these rules.
    std::span<const MediaRows> media;
    // The request's cache_salt: the conversation cache only shares cells between requests with the same salt. Empty: no
    // salt (requests without one share with each other, never with salted ones).
    std::string_view cache_salt;
    // cache_prompt: false reads the whole prompt cold and leaves nothing in the conversation cache (no match, no
    // snapshots, the conversation is not kept), so a benchmark's cold reads do not push real conversations out. True:
    // with the cache.
    bool cache_prompt = true;
    // OpenAI's `prediction` (predicted outputs), tokenized: text the answer is expected to repeat largely (an edited
    // file). An engine with copy drafts copies from it as from the prompt (option copy); drafts are only checked
    // against the tokens the model chooses, so the tokens never change. Empty: none. Engines without copy drafts ignore
    // it.
    std::span<const int32_t> prediction;
    // One tool call at most (tool_choice naming a function, parallel_tool_calls false): a [TOOL_CALLS] in a call's
    // arguments (CallPlace below) would open a second call, so it ends the request as a stop id does: delivered as the
    // last id, FinishReason::stop, never fed. The server cuts the reply at the first call's end anyway; this keeps the
    // engine from writing past it until the cancel arrives, and keeps the overrun out of the conversation cache, so the
    // client's next turn, which goes on after that call, continues the cached conversation instead of reading its end
    // again. The server decides what that [TOOL_CALLS] is (generate.cpp): never shown after a call it counted; after
    // calls that went out as text it is none (text_call below). Engines may ignore it. The stop needs the [ARGS]: a
    // call written name{...} without it (the parser's fallback) is cut by the server only.
    bool one_call = false;
    // Whether a [TOOL_CALLS] inside the thinking opens a call (chat::Parser::reset's think_calls). False when the
    // request forces its call after the thinking (tool_choice required or named) or offers no tools: such a
    // [TOOL_CALLS] is thinking text and the thinking goes on. ThinkControl and one_call (CallPlace) read it alike.
    bool think_calls = true;
    // TextCall above: which calls the parser writes out as text. Empty: every call is a call. ThinkControl and one_call
    // (CallTrack) follow it; an engine that honours one_call must, since the server takes the engine's stop for the end
    // of the first call the client gets (no pass goes on after it).
    TextCall text_call;
    // The server's grammar, which holds the reply to a form (JSON, a tool's schema): null, none. It begins with the reply,
    // where the thinking ends (or at once, if the model opens none), or after each `grammar_trigger` that opens a call.
    std::shared_ptr<const nibbler::Grammar> grammar;
    nibbler::GrammarStart grammar_start{};
    int32_t grammar_trigger = -1;
};

// Where a reply stands, as chat::Parser reads the markers: [THINK] outside a call opens the thinking, [/THINK] closes
// it; a [TOOL_CALLS] opens a call (its name), outside a call or in the arguments, and inside the thinking only where
// calls may start there (RequestSpec::think_calls); the [ARGS] after it opens the arguments; every other marker is text
// where it stands. RequestSpec::one_call stops at a [TOOL_CALLS] in the arguments. One reading for the engines and for
// the server, which follows it to know where the engine stops. A call that the parser turns into text (a name no client
// offered) is still a call here; CallTrack below follows the parser's verdict on it.
enum class CallPlace : uint8_t { outside, thinking, name, args };

inline CallPlace call_place(CallPlace at, int32_t id, bool think_calls) {
    switch (id) {
        case text::tekken::kThink: return at == CallPlace::outside ? CallPlace::thinking : at;
        case text::tekken::kThinkEnd: return at == CallPlace::thinking ? CallPlace::outside : at;
        case text::tekken::kToolCalls: return at == CallPlace::thinking && !think_calls ? at : CallPlace::name;
        case text::tekken::kArgs: return at == CallPlace::name ? CallPlace::args : at;
        default: return at;
    }
}

// Where a request starts: its prompt's last id says it. A forced call's opening ([TOOL_CALLS]name[ARGS]) leaves it in
// the arguments, the server's own [TOOL_CALLS] (tool_choice required) in a name; any other prompt outside a call and
// outside the thinking (no prompt ends inside it: the model opens it, and the server's passes start after a [/THINK]
// or a [TOOL_CALLS] it wrote).
inline CallPlace call_place_start(std::span<const int32_t> prompt) {
    if (prompt.empty()) return CallPlace::outside;
    return prompt.back() == text::tekken::kArgs        ? CallPlace::args
           : prompt.back() == text::tekken::kToolCalls ? CallPlace::name
                                                       : CallPlace::outside;
}

// RequestSpec::one_call's stop: token `id` written where the reply stands at `at`.
inline bool second_call(CallPlace at, int32_t id) { return at == CallPlace::args && id == text::tekken::kToolCalls; }

// CallPlace with the parser's verdict on a call (RequestSpec::text_call). A call to a name no client offered goes out
// as text. If CallPlace stood on in its arguments, one_call's stop would take the next [TOOL_CALLS], which opens the
// first call the client gets or is thinking text, for a second call, and ThinkControl would have left a thinking the
// parser is still in (its budget and loop limit off). So the ids of a call's name are kept until its [ARGS] decides; a
// text call puts the reply back where it stood before the call's [TOOL_CALLS], as the parser does. The engines and the
// server step it alike.
struct CallTrack {
    CallPlace at = CallPlace::outside;
    CallPlace before = CallPlace::outside;   // where the reply stood before the call being named
    std::vector<int32_t> name;               // the ids of that call's name so far (markers there are text)
};

inline CallTrack call_track_start(std::span<const int32_t> prompt) { return CallTrack{call_place_start(prompt)}; }

inline void call_step(CallTrack& t, int32_t id, bool think_calls, const TextCall& text_call) {
    const CallPlace next = call_place(t.at, id, think_calls);
    if (t.at == CallPlace::name) {
        if (next != CallPlace::args) {   // every other id is part of the name ([TOOL_CALLS] and [THINK] included)
            t.name.push_back(id);
            return;
        }
        const bool text = text_call && text_call(t.name);
        t.name.clear();
        t.at = text ? t.before : CallPlace::args;
        return;
    }
    if (next == CallPlace::name) {   // a call opens: from the answer, the thinking or another call's arguments
        t.before = t.at == CallPlace::thinking ? CallPlace::thinking : CallPlace::outside;
        t.name.clear();
    }
    t.at = next;
}

enum class FinishReason : uint8_t {
    stop,       // an end token or a stop id: it was delivered as the last id
    length,     // max_tokens reached, or the context is full
    cancelled,  // cancel(): nothing was delivered after the round the flag was latched in
    error,      // the engine failed; Finish::error says why
};

// Where a request's prompt left the cached conversation it continues before the point the model's own text reached
//: a client that sends earlier turns back changed, or a template that renders them other than the model
// wrote them, makes the cache match only up to the first difference, and the rest is read again. The engine fills it in
// for every request whose lookup found such a conversation; the option cache-trace writes it to a file (the snippets
// are conversation text).
struct CacheDivergence {
    static constexpr int kBefore = 4, kSnip = 16;
    int32_t ideal = -1;           // < 0: none. The conversation's length: its prompt + the reply the model wrote (all
                                  // but the last token, which the next turn reads again): where a client that sends
                                  // everything back unchanged resumes
    int32_t at = 0;               // the first position where the prompt's ids differ from the conversation's
    int32_t prompt = 0;           // the conversation's own prompt length: at >= prompt lies in its last reply
    int32_t end = 0;              // where the conversation's text ends in the new prompt (its last tokens found again
                                  // after `at`; else min(ideal, prompt size)): the part a client that changed nothing
                                  // would not have had read
    int32_t resume = 0;           // where the read restarted (the cache's snapshot at or before `at`)
    int32_t lost = 0;             // end - resume: tokens read again that the cache held before the change
    // ids from at - before_n: the conversation's and the new prompt's (equal for the first before_n)
    int32_t before_n = 0, cached_n = 0, fresh_n = 0;
    std::array<int32_t, kSnip> cached{}, fresh{};
};

// The divergence of `prompt` from a cached conversation (`cached`, whose own prompt had `conv_prompt` ids) given their
// common prefix `lcp` (the cache's match computes it anyway). None (ideal -1) when the prompt continues the whole
// conversation, or is a prefix of it (a retry), or is not this conversation's next turn: then the difference lies
// before the conversation's last reply and that reply's last ids do not come back later in the prompt (another
// conversation that shares a system prompt, an edit that threw the rest away). Costs nothing on the normal path; on a
// divergence one scan of the prompt for the reply's last ids. resume and lost are the caller's.
inline CacheDivergence cache_divergence(std::span<const int32_t> cached, int32_t conv_prompt,
                                        std::span<const int32_t> prompt, int32_t lcp) {
    CacheDivergence d;
    const auto n = static_cast<int32_t>(cached.size()), p = static_cast<int32_t>(prompt.size());
    if (lcp >= n || lcp >= p || n <= 0) return d;
    constexpr int32_t kTail = 12;   // the reply's last ids: long enough not to turn up by chance in other text
    const int32_t k = std::min(kTail, n - lcp - 1);
    int32_t end = -1;
    if (k >= 8) {
        const std::span<const int32_t> tail = cached.subspan(static_cast<size_t>(n - k));
        for (int32_t q = lcp + 1; q + k <= p && end < 0; ++q)
            if (prompt[static_cast<size_t>(q)] == tail[0] &&
                std::equal(tail.begin(), tail.end(), prompt.begin() + q))
                end = q + k;
    }
    if (end < 0) {
        if (lcp < conv_prompt) return d;   // not this conversation's next turn (see above)
        end = std::min(n, p);
    }
    d.ideal = n, d.at = lcp, d.prompt = conv_prompt, d.end = end;
    d.before_n = std::min(lcp, CacheDivergence::kBefore);
    const int32_t from = lcp - d.before_n;
    d.cached_n = std::min(n - from, CacheDivergence::kSnip);
    d.fresh_n = std::min(p - from, CacheDivergence::kSnip);
    std::copy_n(cached.begin() + from, d.cached_n, d.cached.begin());
    std::copy_n(prompt.begin() + from, d.fresh_n, d.fresh.begin());
    return d;
}

// The end of a request with the engine's own clocks: prompt_ms covers the read of the prompt tokens that were not
// cached; predicted_ms runs from the start of decoding to the end; decoded_n is the engine's own count for the rates
// (equal to predicted_n unless the request was cut).
struct Finish {
    FinishReason reason = FinishReason::stop;
    int32_t slot = -1;              // the row it ran in (for /metrics), -1 if it never got one
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;      // taken from the conversation cache
    int32_t predicted_n = 0;        // ids delivered through tokens()
    int32_t decoded_n = 0;
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    int32_t draft_n = 0, draft_accepted = 0;
    int32_t prediction_accepted = 0;  // of draft_accepted: drafts copied from RequestSpec::prediction and kept
    bool clocks = true;             // false: no timings are reported for this request
    const char* error = nullptr;    // FinishReason::error: a static sentence
    CacheDivergence divergence{};   // a trailing member with defaults (an engine that leaves it: none)
};

// While the prompt is read: tokens processed so far (the cached part counted in), out of total.
struct Progress {
    int32_t total = 0;
    int32_t cached = 0;
    int32_t processed = 0;
    double ms = 0.0;                // since the read began
};

// One per request, owned by the server. Every call is made on the launch thread and must not block (the server
// copies and wakes its connection thread). Order: progress* (only while the prompt is read), tokens*, done once.
// After done() returns the engine never touches the Sink again.
class Sink {
public:
    virtual void progress(const Progress&) {}
    // ids of one round; info has one entry per id when logprobs were asked, else it is empty.
    virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
    virtual void done(Finish why) = 0;

protected:
    ~Sink() = default;
};

enum class SlotState : uint8_t { idle, prefill, decoding };

// One row of the snapshot the launch thread publishes after each round.
struct SlotStatus {
    SlotId request = 0;             // 0: idle
    SlotState state = SlotState::idle;
    int32_t prompt_tokens = 0;
    int32_t prefill_done = 0;       // position in the prompt (cached part counted in)
    int32_t reused = 0;             // prompt tokens from the cache
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    float tok_s = 0.0f;             // current writing speed
    float draft_len = 0.0f;         // mean tokens per round so far
    int64_t drafts_offered = 0, drafts_accepted = 0;
    double ttft_s = -1.0;           // engine clock from submit to the first token, < 0 before it
    double prompt_ms = -1.0;        // < 0 while the prompt is read
    double read_ms = 0.0;           // engine time the prompt has been read for, up to prefill_done's last move
};

inline constexpr int kMaxSlots = 64;

// The conversation cache's counters: how often a request found a resume point and how many prompt tokens that saved,
// how many conversations had to go, and how full the snapshot pool is. A pool that stays full while evictions climb
// wants more snapshots (option snapshots) or a larger pool of cache memory. All zero for an engine without a cache.
struct CacheStatus {
    int32_t conversations = 0, idle = 0;          // kept now (idle: no request on them)
    int32_t snapshots_used = 0, snapshots = 0;    // entries of the snapshot pool in use, the pool's size
    int64_t lookups = 0, hits = 0;                // requests matched against the cache, those that resumed
    int64_t tokens_reused = 0;                    // prompt tokens not read again (the resume points' positions)
    int64_t evictions = 0;                        // conversations dropped (or moved to the host tier) for room
    int64_t snapshots_taken = 0;
    // why: hits in place / branched; evictions for a snapshot entry / KV pages, and of those the conversations a later
    // request had branched off; older snapshots let go inside a conversation; entries a full pool took from idle
    // conversations instead of evicting one (each keeps the one its next turn resumes from)
    int64_t takeovers = 0, forks = 0, evictions_snapshots = 0, evictions_pages = 0, evictions_branched = 0;
    int64_t snapshots_thinned = 0, snapshots_dropped = 0;
    int32_t host_conversations = 0;               // a tier in host memory, if an engine has one: conversations there now
    int64_t host_saves = 0, host_restores = 0;    // copies out and back
    // CacheDivergence: requests that left the conversation they continue before its ideal point, the tokens that cost
    // (CacheDivergence::lost, summed), and the newest one's positions (-1: none yet)
    int64_t divergences = 0, divergence_tokens_lost = 0;
    int32_t divergence_last_at = -1, divergence_last_ideal = -1;
    // Read ahead: replies read again while the engine idled, in the form a client that drops the
    // thinking sends them back, and the tokens read; requests that resumed from one and the tokens it spared them;
    // reads a request stopped; ones dropped unused; the time the kept ones took, and the longest chunk part one ran
    // (the longest a request that came during a read ahead waited for it)
    int64_t ahead_reads = 0, ahead_tokens = 0, ahead_hits = 0, ahead_used = 0, ahead_cancelled = 0, ahead_dropped = 0;
    double ahead_ms = 0, ahead_part_max_ms = 0;
};

// A copy, cheap enough to take for every status request (about 5 KB, no allocation).
struct StatusSnapshot {
    uint64_t round = 0;             // rounds run since start
    int32_t n_ctx = 0;
    int32_t total_slots = 0;        // rows of `slots` that are in use
    int32_t queued = 0;             // submitted requests waiting for a slot
    std::array<SlotStatus, kMaxSlots> slots{};
    CacheStatus cache{};            // a trailing member with defaults (an engine that leaves it: zeros)
};

class Engine {
public:
    virtual ~Engine() = default;

    // Any thread. Queued for the launch thread; the sink must live until its done() has returned.
    virtual Result<SlotId> submit(const RequestSpec&, Sink*) = 0;
    // Any thread, any time, also after done(): sets the request's cancel flag. Unknown ids are ignored.
    virtual void cancel(SlotId) = 0;
    // Any thread: a copy of the snapshot the launch thread published last.
    virtual StatusSnapshot status() const = 0;
    // True if submit() honours RequestSpec::think. The default keeps every engine working: the server then ends the
    // thinking itself with a second pass, which the conversation cache makes cheap.
    virtual bool think_control() const { return false; }
};

}  // namespace fp4
