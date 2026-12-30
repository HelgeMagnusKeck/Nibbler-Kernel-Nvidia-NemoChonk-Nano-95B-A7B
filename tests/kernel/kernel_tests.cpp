// kernel_tests.cpp - the part of the kernel that faces the server: which GPUs and folders it accepts and what it says
// about the others, the options, the worked examples of the chat format through the server's interface, prompts with a
// demanded call, replies as the server's events, where the library's lines go, and the trace of conversations that were
// read again. No GPU; needs the model's params.json, its safetensors files' headers and its tokenizer.
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <thread>

#include "kernel/cache_trace.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "nano/log.h"
#include "nano/weights.h"
#include "tests/devdirs.h"

using namespace nibbler;
using namespace nano5;

extern "C" const NibKernel* nibbler_kernel(void);
namespace nano5 {
Result<> runs_on(const Device& d);
}

namespace {

int g_checks = 0, g_failed = 0;
void check(bool ok, std::string_view what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
}
bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

NibStr str(std::string_view s) { return {s.data(), s.size()}; }
NibError into(std::string& s) {
    return {&s, [](void* to, int32_t, NibStr why) { static_cast<std::string*>(to)->assign(why.data, why.size); }};
}

void gpus() {
    const auto runs = [](int major, int minor, int sms, std::string& why) {
        const auto r = nano5::runs_on({.arch = std::format("{}.{}", major, minor), .name = "the GPU", .units = sms});
        why = r ? "" : r.error().message;
        return r.has_value();
    };
    std::string why;
    check(runs(12, 1, 48, why), "runs on N1X and GB10");
    check(!runs(12, 0, 170, why) && has(why, "12.1") && has(why, "the GPU has 12.0"), "refuses a desktop Blackwell: " + why);
}

void folders(const std::string& model) {
    const auto probe = [](std::string_view folder, NibModel& m, std::string& why) {
        why.clear();
        m = {.size = sizeof m};
        return nibbler_kernel()->probe(str(folder), &m, into(why)) != 0;
    };
    NibModel m;
    std::string why;
    check(probe(model, m, why) && m.max_context == 2097152, "knows its model: " + why);
    const auto folder = std::filesystem::temp_directory_path() / "nano5-kernel-tests";
    std::filesystem::create_directories(folder);
    check(!probe(folder.string(), m, why) && has(why, "params.json"), "refuses a folder without params.json: " + why);
    std::ofstream(folder / "tekken.json") << "{}";
    const auto other = [&](const char* params) {
        std::ofstream(folder / "params.json") << params;
        return probe(folder.string(), m, why);
    };
    check(!other("{") && has(why, "JSON"), "refuses a broken params.json: " + why);
    check(!other(R"({"dim":4096,"n_layers":32})") && has(why, "no Mistral 5 Nano"), "refuses another model: " + why);
    check(!other(R"({"hybrid_layer_pattern":"x","dim":4096})") && has(why, "Mistral-5-Nano-95B-A7B"), "refuses another size: " + why);
    std::filesystem::remove_all(folder);
}

void option_table(const std::string& model) {
    const auto make = [&](std::initializer_list<std::pair<const char*, const char*>> set, std::string_view store = {}) {
        Options o(options());
        for (const auto& [name, value] : set)
            if (const auto r = o.set(name, value); !r) check(false, r.error().message);
        Start s;
        s.folder = model, s.options = &o, s.store = store;
        return settings(s);
    };
    const auto d = make({});
    check(d.has_value(), "the defaults make a start");
    if (!d) return std::printf("%s\n", d.error().message.c_str()), void();
    check(d->max_context == 131072 && d->slots == 4 && d->cache && d->snapshots == 2 && d->snap_stride == 0 && !d->ctx_strict &&
              !d->kv8 && !d->kv_pool && !d->trunk8 && !d->head8 && !d->trunk4 && !d->moe_sparse && d->expert_s2 && d->mtp == 0 &&
              d->mtp_hot == 0 && d->copy == 0 && d->copy_wide == 0 && d->prompt_a8 == 0 && d->kv_disk_dir.empty(),
          "the defaults: the model as it is stored");
    const auto e = make({{"trunk8", "on"}, {"trunk4", "gdp,dsa"}, {"trunk4-skip", "0-2,39"}, {"prompt-a8", "2"}, {"copy", "32"},
                         {"copy-wide", "128"}, {"mtp", "1"}, {"kv-disk-gib", "2"}}, "store");
    check(e && e->trunk8 && e->trunk4 == (fp4::nano::kT4Gdp | fp4::nano::kT4Dsa) && e->trunk4_skip == ((1ull << 39) | 7) &&
              e->prompt_a8 == 2 && e->copy == 32 && e->copy_wide == 128 && e->mtp == 1 && e->kv_disk_dir == "store",
          "what is set arrives");
    const Options untouched(options());
    const auto v = vision_settings(untouched);
    check(v && v->on && v->image_size == 1540 && v->patch_rows() == 12100, "pictures are on, up to 1540 pixels");
    const auto refused = [&](std::initializer_list<std::pair<const char*, const char*>> set, std::string_view says) {
        const auto r = make(set);
        check(!r && has(r.error().message, says), says);
    };
    refused({{"slots", "33"}}, "slots is 33");
    refused({{"context", "3000000"}}, "context is 3000000");
    refused({{"trunk4", "gdp,x"}}, "trunk4 is 'gdp,x'");
    refused({{"trunk4-skip", "40"}}, "trunk4-skip is '40'");
    refused({{"experts-cache-gib", "2"}}, "experts-host-gib");
    Options o(options());
    check(!o.set("copy-wide", "32") && !o.set("prompt-a8", "3"), "choices take their values only");
    // what changes a reply says so
    for (const Option& x : options())
        for (const char* name : {"kv8", "trunk8", "router8", "head8", "trunk4", "moe-sparse", "prompt-a8", "prompt-moe4", "prompt-t4x2",
                                 "prompt-gdpc", "prompt-dsa8", "mtp-sample"})
            if (x.name == std::string_view(name)) check(x.changes_output, std::string(name) + " is marked");
}

struct Text {
    std::string reasoning, content, calls;   // a call as name(arguments), "..." behind an unfinished one
    std::vector<std::pair<std::string, std::string>> list;
    size_t read = 0;                         // tokens until the reply was over
};
// Reads a reply token by token, as the server does; without an end token it is cut off there.
Text read(const NanoFront& f, const Prompt& p, std::span<const int32_t> ids) {
    Text t;
    std::string streamed;
    const auto parser = f.parser(p);
    std::vector<Event> events;
    const auto take = [&] {
        for (const Event& e : events) {
            switch (e.kind) {
            case EventKind::reasoning: t.reasoning += e.text; break;
            case EventKind::content: t.content += e.text; break;
            case EventKind::tool_start: t.calls += e.name, streamed.clear(); break;
            case EventKind::tool_args: streamed += e.text; break;
            case EventKind::tool_end:
                t.calls += "(" + streamed + ")" + (e.complete ? "" : "...");
                t.list.emplace_back(e.name, streamed);
                check(!e.name.empty() && (e.text == streamed || !e.complete), "a call's end repeats its name and arguments");
                check(e.raw.starts_with("[TOOL_CALLS]") && (!e.complete || e.raw.ends_with(e.text)), "and has the call as it was written");
                break;
            }
        }
        events.clear();
    };
    bool over = false;
    while (!over && t.read < ids.size()) over = parser->push(ids[t.read++], events), take();
    if (!over) parser->finish(events), take();
    return t;
}
Text read(const NanoFront& f, const Prompt& p, std::string_view reply) {
    std::vector<int32_t> ids;
    f.encode(reply, true, ids);
    return read(f, p, ids);
}

// tests/reference/chat_examples.json: requests with their prompts, and replies with what is in them.
void worked_examples(const NanoFront& f) {
    std::ifstream in(FP4_REPO_DIR "/tests/reference/chat_examples.json", std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    if (!doc.parse(text)) return check(false, "chat_examples.json is read");
    const auto numbers = [](const json::Value& list) {
        std::vector<int32_t> ids;
        for (const json::Value& v : list.items()) ids.push_back(static_cast<int32_t>(v.as_int64()));
        return ids;
    };
    const auto compare = [&](const Prompt& p, const std::vector<int32_t>& ids, const json::Value& want, const std::string& name) {
        const Text t = read(f, p, ids);
        std::string_view content = t.content;
        const json::Value& calls = want["tool_calls"];
        if (calls.size() > 0) content.remove_prefix(std::min(content.find_first_not_of(" \n"), content.size()));
        bool same = t.reasoning == want["reasoning"].as_string() && content == want["content"].as_string() && t.list.size() == calls.size();
        for (size_t i = 0; same && i < t.list.size(); ++i)
            same = t.list[i].first == calls[i]["name"].as_string() && t.list[i].second == calls[i]["arguments"].as_string();
        check(same, name + ": the reply: '" + t.reasoning + "' '" + t.content + "' " + t.calls);
    };
    int prompts = 0, replies = 0;
    for (const json::Value& x : doc.root()["prompts"].items()) {
        const std::string name(x["title"].as_string());
        std::string request;
        json::dump(x["request"], request, {.ensure_ascii = false});
        const auto p = f.chat(request, {.want_text = true});
        check(p && std::ranges::equal((*p)->ids, numbers(x["ids"])) && (*p)->text == x["text"].as_string(), name + ": the prompt");
        ++prompts;
        if (p && x.find("reply")) compare(**p, numbers(x["reply"]["ids"]), x["reply"]["parsed"], name), ++replies;
    }
    // these replies stand without a request: with a tool of every name they call
    for (const json::Value& x : doc.root()["replies"].items()) {
        std::string tools;
        for (const json::Value& c : x["parsed"]["tool_calls"].items())
            tools += std::format(R"({}{{"type":"function","function":{{"name":"{}","parameters":{{"type":"object"}}}}}})",
                                 tools.empty() ? "" : ",", c["name"].as_string());
        const auto p = f.chat(R"({"messages":[{"role":"user","content":"x"}],"tools":[)" + tools + "]}", {});
        if (p) compare(**p, numbers(x["ids"]), x["parsed"], std::string(x["title"].as_string())), ++replies;
        else check(false, p.error().message);
    }
    std::printf("worked examples: %d prompts, %d replies\n", prompts, replies);
}

constexpr std::string_view kTools =
    R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},)"
    R"({"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{}}}}])";

void prompts(const NanoFront& f, const std::string& model) {
    const auto chat_with = [](const NanoFront& front, std::string_view more) {
        std::string r = R"({"messages":[{"role":"user","content":"Hello"}])";
        if (!more.empty()) r += "," + std::string(more);
        return front.chat(r + "}", {});
    };
    const auto chat = [&](std::string_view more) { return chat_with(f, more); };
    const auto of = [](const Result<std::unique_ptr<Prompt>>& p) -> const NanoPrompt& {
        return static_cast<const NanoPrompt&>(**p);
    };
    const auto plain = chat({});
    check(plain && !(*plain)->thinking && (*plain)->may_think && (*plain)->effort == "high" && (*plain)->after_thinking.empty() &&
              !of(plain).rendered.segments.empty(), "the model may open a thinking, at the highest usual effort");
    if (!plain) return;
    Text t = read(f, **plain, "[THINK]I greet.[/THINK]Hello! \xF0\x9F\x98\x80</s>");
    check(t.reasoning == "I greet." && t.content == "Hello! \xF0\x9F\x98\x80" && t.calls.empty(), "thinking, then the answer");
    t = read(f, **plain, "Hello![THINK]More?[/THINK] Bye.</s>");
    check(t.content == "Hello! Bye." && t.reasoning == "More?", "a thinking later on: " + t.content + "|" + t.reasoning);
    t = read(f, **plain, "[TOOL_CALLS]run[ARGS]{}</s>");
    check(t.calls.empty() && !t.content.empty(), "without tools a call is text: " + t.content);

    for (const auto& [sent, used] : {std::pair{R"("reasoning_effort":"none")", "low"}, std::pair{R"("reasoning_effort":"low")", "low"},
                                     std::pair{R"("reasoning_effort":"medium")", "high"}, std::pair{R"("reasoning_effort":"xhigh")", "max"},
                                     std::pair{R"("chat_template_kwargs":{"enable_thinking":false})", "low"},
                                     std::pair{R"("reasoning_effort":"low","effort_from_budget":true)", "high"}}) {
        const auto p = chat(sent);
        check(p && (*p)->effort == used, std::string(sent) + " is " + used);
    }

    const std::string named = R"("tool_choice":{"type":"function","function":{"name":"read_file"}},)" + std::string(kTools);
    const auto now = chat(R"("reasoning_effort":"low",)" + named);
    check(now && !of(now).opening.empty() && std::ranges::equal((*now)->ids.last(of(now).opening.size()), of(now).opening) &&
              !(*now)->may_think && of(now).one_call, "at the lowest effort a named call opens at the end of the prompt, without a thinking");
    if (now) {
        t = read(f, **now, R"({"path": "a.txt"}</s>)");
        check(t.calls == R"(read_file({"path": "a.txt"}))" && t.content.empty(), "and the reply has the whole call: " + t.calls);
        t = read(f, **now, R"({"path": "a.t)");
        check(t.calls.starts_with("read_file(") && t.calls.ends_with("..."), "a reply cut inside its call says so");
        t = read(f, **now, R"({"path": "a"}[TOOL_CALLS]list_files[ARGS]{}</s>)");
        check(t.calls == R"(read_file({"path": "a"}))", "a second call ends the reply: " + t.calls);
    }
    const auto later = chat(named);
    if (later && now) {
        check((*later)->may_think && of(later).opening.empty() && of(later).one_call && of(later).tokens.size() == (*later)->ids.size() &&
                  std::ranges::equal((*later)->after_thinking, of(now).opening), "at the others it comes after the thinking");
        t = read(f, **later, R"([THINK]Which?[/THINK][TOOL_CALLS]read_file[ARGS]{"path": "a.txt"}</s>)");
        check(t.calls == R"(read_file({"path": "a.txt"}))" && t.reasoning == "Which?" && t.content.empty(),
              "and the thinking stays out of its arguments: " + t.calls);
    } else check(false, "a named call at the usual effort");
    const auto any = chat(R"("tool_choice":"required",)" + std::string(kTools));
    check(any && (*any)->may_think && of(any).opening.empty() && std::ranges::equal((*any)->after_thinking, std::vector<int32_t>{kCallOpen}) &&
              !of(any).one_call, "a demanded call among several comes after the thinking");
    const auto one = chat(R"("parallel_tool_calls":false,)" + std::string(kTools));
    if (one) {
        t = read(f, **one, R"(Look:[TOOL_CALLS]list_files[ARGS]{}[TOOL_CALLS]list_files[ARGS]{}</s>)");
        check(of(one).one_call && t.calls == "list_files({})list_files({})" && t.content == "Look:", "one call only is the engine's to keep: " + t.calls);
    } else check(false, "a request for one call");
    const auto free = chat(kTools);
    if (!free) return check(false, "a request with tools");
    t = read(f, **free, R"([THINK]Hm.[/THINK][TOOL_CALLS]list_files[ARGS]{}[TOOL_CALLS]read_file[ARGS]{"path": "b"}</s>)");
    check(t.calls == R"(list_files({})read_file({"path": "b"}))" && t.reasoning == "Hm.", "calls the model makes by itself: " + t.calls);
    t = read(f, **free, R"([TOOL_CALLS]read_file[ARGS]42</s>)");
    check(t.calls == "read_file(42)", "arguments that are no object: " + t.calls);
    t = read(f, **free, R"([TOOL_CALLS]write_file[ARGS]{"path": "b"}</s>)");
    check(t.calls == R"(write_file({"path": "b"}))", "a function nobody offered is called all the same: " + t.calls);
    t = read(f, **free, R"([TOOL_CALLS]read_file[ARGS]{"path": "the "new" one.txt"}</s>)");
    json::Document mended;
    check(t.list.size() == 1 && mended.parse(t.list[0].second) && mended.root()["path"].as_string() == R"(the "new" one.txt)",
          "quotes without their backslash are mended: " + t.calls);
    {
        Options o(options());
        check(o.set("unknown-calls-as-text", "on").has_value(), "unknown-calls-as-text");
        const auto strict = NanoFront::open({.folder = model, .options = &o}, 2097152);
        const auto p = strict ? chat_with(**strict, kTools) : std::unexpected(strict.error());
        t = p ? read(**strict, **p, R"([TOOL_CALLS]write_file[ARGS]{"path": "b"}</s>)") : Text{};
        check(t.calls.empty() && has(t.content, "write_file"), "unless the user wants it as text: " + t.content);
    }

    const auto edit = chat(R"("prediction":{"type":"content","content":[{"type":"text","text":"int main() {}"}]})");
    check(edit && !of(edit).prediction.empty(), "the client's prediction is kept for the drafts");
    const auto schema = f.chat(R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":)"
                               R"({"name":"n","schema":{"type":"object","properties":{"zebra":{"type":"string"}}}}}})", {.want_text = true});
    check(schema && has((*schema)->text, "zebra"), "the model is told the schema of its answer");
    const auto flat = f.chat(R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema",)"
                             R"("name":"n","schema":{"type":"object","properties":{"zebra":{"type":"string"}}}}})", {.want_text = true});
    check(schema && flat && (*flat)->text == (*schema)->text, "the same with the fields beside the type");

    check(!f.chat("{", {}) && !f.chat(R"({"messages":[{"role":"nobody","content":"x"}]})", {}), "broken requests are refused");
    const auto picture = f.chat(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:,"}}]}]})", {});
    check(!picture && has(picture.error().message, "image 1 of the request"), "a picture the server did not take in is refused");

    const auto raw = f.prompt("[INST]x", true);
    const auto literal = f.prompt("[INST]x", false);
    check(raw && literal && (*raw)->ids.size() == 3 && (*literal)->ids.size() > 3 && (*raw)->ids[0] == 1 && (*literal)->ids[0] == 1,
          "control tokens as tokens or as text, behind <s>");
    check(!f.prompt("", true), "an empty prompt is refused");
    const int32_t good[] = {1, 1002, 1003}, bad[] = {1, 262144};
    check(f.prompt(good) && !f.prompt(bad), "token ids are checked");
    check(f.special(2) && !f.special(5000) && f.token_bytes(2) == "</s>", "control tokens have names");

    // the front serves many connections at once
    std::vector<std::thread> threads;
    std::vector<int> same(8);
    for (int& s : same)
        threads.emplace_back([&] {
            const auto p = chat(R"("tool_choice":"required",)" + std::string(kTools));
            s = p && std::ranges::equal((*p)->ids, (*any)->ids);
        });
    for (auto& th : threads) th.join();
    check(std::ranges::count(same, 1) == 8, "eight threads get the same prompt");
}

// The lines without a LogTo go to stderr, which nobody here reads; with one, nothing does.
void logging() {
    using fp4::LogLevel;
    std::vector<std::string> outer, inner;
    const auto into_list = [](std::vector<std::string>& to) {
        return [&to](LogLevel l, std::string_view line) { to.push_back(std::to_string(static_cast<int>(l)) + std::string(line)); };
    };
    {
        const fp4::LogTo a(into_list(outer), false);
        fp4::log_info("{} GiB", 3);
        fp4::log_detail("a table\n");
        {
            const fp4::LogTo b(into_list(inner), true);
            fp4::log_warning("careful");
            fp4::log_detail("one\n\ntwo\nthree");
        }
        fp4::log_error("over");
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t)
            threads.emplace_back([] { for (int i = 0; i < 100; ++i) fp4::log_info("line"); });
        for (auto& t : threads) t.join();
    }
    check(outer.size() == 402 && outer[0] == "03 GiB" && outer[1] == "2over", "whole lines with their level, no details");
    check(inner == std::vector<std::string>{"1careful", "0one", "0", "0two", "0three"},
          "the newest gets the lines, details cut into lines");
}

void cache_trace(const NanoFront& f) {
    const auto ids = [&](std::string_view text) {
        std::vector<int32_t> v;
        f.encode(text, true, v);
        return v;
    };
    const std::string question = "<s>[INST]Name a colour.[/INST]";
    const std::string next = "</s>[INST]And another one.[/INST]";
    const auto prompt = ids(question), had = ids(question + "Sure:\t\"dark green\" is a colour that many people like.");
    const auto changed = ids(question + "Sure:\t\"dark blue\" is a colour that many people like." + next);
    fp4::Finish finish;
    finish.slot = 2;
    finish.divergence = fp4::cache_divergence(had, static_cast<int32_t>(prompt.size()), changed,
                                              static_cast<int32_t>(std::ranges::mismatch(had, changed).in1 - had.begin()));
    const std::string line = divergence_line(f.tokenizer(), finish.divergence, 1, 2);
    check(has(line, "request 1 (slot 2)") && has(line, "in its last reply") && has(line, "green") && has(line, "blue") && !has(line, "\n"),
          "the trace shows both texts: " + line);

    const auto file = std::filesystem::temp_directory_path() / u8"nano5 kernel_tests \u00e4.txt";
    const std::u8string name = file.u8string();
    const std::string path(name.begin(), name.end());
    std::filesystem::remove(file);
    for (int k = 0; k < 2; ++k) {
        const auto trace = CacheTrace::open(path, f.tokenizer());
        check(trace.has_value(), "the trace's file opens");
        if (!trace) return;
        (*trace)->add(finish);
        (*trace)->add(fp4::Finish{});
    }
    std::ifstream in(file, std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    in.close();
    check(text == line + "\n" + line + "\n", "a line per changed conversation, added to what the file has");
    std::filesystem::remove(file);
    const auto bad = CacheTrace::open(path + "/no/such/folder", f.tokenizer());
    check(!bad && has(bad.error().message, "cache-trace"), "a file that cannot be written is an error");
}

}  // namespace

int main() {
    const std::string model = fp4::model::dev_model_dir();
    gpus();
    folders(model);
    option_table(model);
    const Options options(nano5::options());
    const auto front = NanoFront::open({.folder = model, .options = &options}, 2097152);
    check(front.has_value(), "the front opens");
    logging();
    if (front) worked_examples(**front), prompts(**front, model), cache_trace(**front);
    else std::printf("%s\n", front.error().message.c_str());
    std::printf("kernel_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
