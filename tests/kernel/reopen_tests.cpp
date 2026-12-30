// reopen_tests.cpp - the loaded model by the interface's own functions, twice in one process: the front makes the prompts,
// the engine answers them, and the second load must answer like the first, token for token, and leave no memory behind. A
// thinking, a limit on it, a call, a repeated text with drafts, a list held to its form by a grammar, a picture: once with
// the model as it is stored and once with the options for speed. The picture's answer must name what is in it. A last load
// without drafts must write what the drafts wrote.
//
// usage: nano5_reopen_tests [--loads 2]
// GPU: about two minutes. The 4-bit side file is used when NANO5_TRUNK4_FILE names one.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>

#include "kernel/engine.h"
#include "kernel/vision.h"
#include "sdk/nvidia/device.h"
#include "tests/devdirs.h"
#include "tests/kernel/pictures.h"

using namespace nibbler;
using namespace nano5;
using namespace mediatest;

extern "C" const NibKernel* nibbler_kernel(void);

namespace {

bool expect(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    return check(ok, what);
}

class Wait final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override {
        std::lock_guard lock(mutex_);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
    }
    void done(const Finish& f) override {
        std::lock_guard lock(mutex_);
        finish_ = f, error_ = f.error, over_ = true;
        wake_.notify_all();
    }
    void wait() {
        std::unique_lock lock(mutex_);
        wake_.wait(lock, [&] { return over_; });
    }
    std::vector<int32_t> ids_;
    Finish finish_;
    std::string error_;

private:
    std::mutex mutex_;
    std::condition_variable wake_;
    bool over_ = false;
};

struct Ask {
    const char* name;
    std::string request;
    int32_t max_tokens, think_budget = 0;
    std::vector<std::string_view> words;   // that the reply must have
    std::shared_ptr<const Grammar> grammar = nullptr;
};

// Digits, commas and spaces between brackets, from the end of the thinking to the closing bracket.
class List final : public Grammar {
public:
    explicit List(const NanoFront& front) : front_(front) {}
    std::unique_ptr<GrammarState> start() const override { return std::make_unique<State>(front_); }

private:
    class State final : public GrammarState {
    public:
        explicit State(const NanoFront& front) : front_(front) {}
        bool accept(int32_t id) override {
            if (!allowed(id)) return false;
            text_ += front_.token_bytes(id);
            return true;
        }
        void rollback(int32_t) override {}   // the engine accepts only what it has chosen
        int32_t fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int32_t) override {
            list.clear();
            std::ranges::fill(bits, 0u);
            for (int32_t id = 0; id < front_.facts().vocab; ++id)
                if (allowed(id)) bits[static_cast<size_t>(id) >> 5] |= 1u << (id & 31);
            return -1;
        }
        bool done() const override { return text_.ends_with(']'); }

    private:
        bool allowed(int32_t id) const {
            const std::string_view s = front_.token_bytes(id);
            if (id < 1000 || s.empty()) return false;   // the first thousand are the control tokens
            if (text_.empty()) return s == "[";
            return s.find_first_not_of("0123456789, ") == std::string_view::npos || (s == "]" && text_.size() > 40);
        }
        const NanoFront& front_;
        std::string text_;
    };
    const NanoFront& front_;
};
std::string say(std::string_view text, std::string_view more = "") {
    return std::format(R"({{"messages":[{{"role":"user","content":"{}"}}],"reasoning_effort":"low"{}}})", text, more);
}

std::unique_ptr<Engine> open(const Start& start) {
    const auto t = std::chrono::steady_clock::now();
    const auto s = settings(start);
    const auto v = vision_settings(*start.options);
    if (!s || !v) return std::printf("%s\n", (s ? v.error() : s.error()).message.c_str()), nullptr;
    auto encoder = open_encoder(s->model_dir, *v);
    if (!encoder) return std::printf("the image encoder: %s\n", encoder.error().message.c_str()), nullptr;
    auto e = open_engine(*s, *start.front, std::make_unique<Vision>(std::move(*encoder)));
    if (!e) return std::printf("the engine: %s\n", e.error().message.c_str()), nullptr;
    std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    return std::move(*e);
}

using Set = std::vector<std::pair<std::string, std::string>>;
// `replies`: what an earlier run wrote, if there is something in it, and this one must write too; else what this one writes.
int run(const char* name, const Set& set, int loads, std::vector<std::vector<int32_t>>& replies) {
    std::printf("%s\n", name);
    const std::string folder = fp4::model::dev_model_dir();
    Options o(options());
    for (const auto& [option, value] : set)
        if (const auto r = o.set(option, value); !r) return std::printf("%s\n", r.error().message.c_str()), 1;
    Start start{.folder = folder, .options = &o};
    const auto front = NanoFront::open(start, 1 << 21);
    if (!front) return std::printf("%s\n", front.error().message.c_str()), 1;
    start.front = front->get();

    const FakePicture picture = shapes();
    const Media* const media[] = {&picture};
    std::string code;
    for (int i = 0; i < 24; ++i) code += std::format("def step_{0}(value):\\n    return value * {0} + offset_{0}\\n\\n", i);
    const Ask asks[] = {
        {"a thinking", say("How many prime numbers are there below 60? Answer with the number."), 400, 0, {"17"}},
        {"a thinking that is ended", say("Plan a three day trip through Norway."), 200, 60, {}},
        {"a call", say("What is the weather in Oslo?", R"(,"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])"),
         200, 0, {"get_weather", "Oslo"}},
        {"a text again", say("Repeat this file exactly, with offset renamed to shift:\\n\\n" + code), 900, 20, {"shift_7"}},
        {"a list held to its form", say("Write the numbers from 1 to 60. Begin with a sentence that says what you do."), 400, 60, {"[1, 2, 3", "59, 60]"},
         std::make_shared<List>(**front)},
        {"a picture", ask(picture_part(0) + "," + text_part("Describe the shapes in this picture: their colours and which is on the left."),
                          R"(,"reasoning_effort":"low")"), 200, 0, {"red", "blue", "circle", "left"}},
    };
    const uint64_t held = gpu::held().device;
    const bool known = !replies.empty();
    replies.resize(std::size(asks));
    for (int load = 1; load <= loads; ++load) {
        auto engine = open(start);
        if (!expect(engine != nullptr, std::format("load {}", load))) return 1;
        for (size_t i = 0; i < std::size(asks); ++i) {
            const Ask& a = asks[i];
            auto p = (*front)->chat(a.request, {.media = media});
            if (!expect(p.has_value(), std::string(a.name) + ": a prompt" + (p ? "" : ": " + p.error().message))) return 1;
            if (const auto done = engine->prepare(**p, false); !done) return expect(false, done.error().message), 1;
            Wait w;
            Request r{.prompt = p->get(), .max_tokens = a.max_tokens, .sampling = {.temperature = 0, .seed = 1}, .cache = false};
            r.think_budget = a.think_budget;
            r.grammar = a.grammar, r.grammar_start = GrammarStart::after_thinking;
            if (const auto id = engine->submit(r, &w); !id) return expect(false, id.error().message), 1;
            w.wait();
            std::string text;
            for (const int32_t t : w.ids_) text += (*front)->token_bytes(t);
            const Finish& f = w.finish_;
            bool good = f.reason == FinishReason::stop || f.reason == FinishReason::length;
            for (const std::string_view word : a.words) good = good && has(text, word);
            expect(good, std::format("{}: {} tokens in {:.0f} ms, {} of {} drafts kept, {:016x}", a.name, w.ids_.size(), f.write_ms, f.drafts_kept,
                                     f.drafted, fnv1a(w.ids_.data(), w.ids_.size() * 4)));
            if (!good) std::printf("%s %s\n", text.c_str(), w.error_.c_str());
            if (load == 1 && !known) replies[i] = w.ids_;
            else expect(w.ids_ == replies[i], "token for token as before");
        }
        engine.reset();
        expect(gpu::held().device == held, "closing it gives all its memory back");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int loads = 2;
    if (argc == 3 && std::string_view(argv[1]) == "--loads") loads = std::atoi(argv[2]);
    if (const auto d = gpu::start(); !d) return std::printf("ERROR: %s\n", d.error().message.c_str()), 1;
    const Set small = {{"context", "8192"}, {"slots", "2"}};
    std::vector<std::vector<int32_t>> stored, quick;
    int stopped = run("the model as it is stored", small, loads, stored);
    Set fast = small;
    for (const char* on : {"trunk8", "head8", "kv8", "moe-sparse", "prompt-moe4"}) fast.emplace_back(on, "on");
    for (const auto& [name, value] : Set{{"head-screen", "16384"}, {"prompt-a8", "2"}}) fast.emplace_back(name, value);
    if (const char* file = std::getenv("NANO5_TRUNK4_FILE"); file && *file)
        fast.insert(fast.end(), {{"trunk4", "gdp,dsa,dense,shared,mtp"}, {"trunk4-file", file}, {"prompt-t4x2", "on"}});
    Set drafts = fast;
    for (const auto& [name, value] : Set{{"mtp", "1"}, {"copy", "32"}, {"copy-wide", "128"}}) drafts.emplace_back(name, value);
    if (!stopped) stopped = run("with the options for speed", drafts, loads, quick);
    if (!stopped) stopped = run("the same without drafts", fast, 1, quick);
    std::printf("reopen_tests: %d checks, %d failed\nRESULT %s\n", checks, failed, stopped || failed ? "FAIL" : "PASS");
    return stopped || failed ? 1 : 0;
}
