// kernel.cpp - what the server learns from this kernel file: its name and options, the GPUs it runs on, the folders it
// can load, and how to start it.
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>

#include "kernel/cache_trace.h"
#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "kernel/version.h"
#include "nano/config.h"
#include "nano/log.h"
#include "nano/weights.h"
#include "sdk/json/writer.h"
#include "sdk/nvidia/device.h"

namespace nano5 {

using namespace nibbler;

namespace {

// The library's lines to the server's log while the result lives. The long ones, which explain a start in full, only with
// NANO5_VERBOSE=1: they are for those who measure.
std::unique_ptr<fp4::LogTo> log_to(Host* host) {
    if (!host) return nullptr;
    const char* verbose = std::getenv("NANO5_VERBOSE");
    return std::make_unique<fp4::LogTo>(
        [host](fp4::LogLevel level, std::string_view line) {
            host->log(level == fp4::LogLevel::error     ? Host::Level::error
                      : level == fp4::LogLevel::warning ? Host::Level::warning
                                                        : Host::Level::info,
                      line);
        },
        verbose && *verbose && *verbose != '0');
}

}  // namespace

// tests/kernel asks it about GPUs that this computer does not have.
Result<> runs_on(const Device& d) {
    if (d.arch != "12.1")
        return fail("this kernel is built for compute capability 12.1 (NVIDIA N1X and GB10); {} has {}", d.name, d.arch);
    return {};
}

namespace {

Result<Model> probe(std::string_view folder) {
    const std::filesystem::path path(std::u8string(folder.begin(), folder.end()));
    std::error_code error;
    for (const char* file : {"params.json", "tekken.json"})
        if (!std::filesystem::is_regular_file(path / file, error)) return fail("{} has no {}", folder, file);
    std::ifstream in(path / "params.json", std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    if (!doc.parse(text)) return fail("params.json is not JSON: {}", json::message(doc.error().code));
    if (doc.root()["hybrid_layer_pattern"].is_null())
        return fail("the model is no Mistral 5 Nano: its params.json has no hybrid_layer_pattern");
    const auto config = fp4::nano::load_config(path / "params.json");
    if (!config) return fail("this kernel runs Mistral-5-Nano-95B-A7B: {}", config.error().message);
    return Model{"mistral-5-nano", 1 << 21};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto model = probe(start.folder);
    if (!model) return std::unexpected(model.error());
    auto f = NanoFront::open(start, model->max_context);
    if (!f) return std::unexpected(f.error());
    return std::move(*f);
}

// What a CUDA context takes of the GPU's memory before anything is loaded.
constexpr uint64_t kContextBytes = 160ull << 20;

std::string detail(const fp4::nano::StartPlan& p, const VisionMemory& vision, uint64_t engine) {
    std::string out(4096, '\0');
    json::Writer w(out.data(), out.size());
    const uint64_t weights = p.weights + p.stage, pinned = p.pinned + vision.pinned;
    w.begin_object();
    w.key("device").unsigned_integer(weights + engine + vision.device);
    w.key("deviceWeights").unsigned_integer(weights).key("deviceStaging").unsigned_integer(p.stage);
    w.key("deviceExpertCache").unsigned_integer(p.expert_cache);
    w.key("deviceEngine").unsigned_integer(engine).key("deviceVision").unsigned_integer(vision.device);
    w.key("deviceHeadroom").unsigned_integer(p.kept);   // kept free above `device`
    w.key("engineKvPool").unsigned_integer(p.kv).key("engineSlots").unsigned_integer(p.slot_state);
    w.key("enginePrompt").unsigned_integer(p.prompt);
    w.key("engineOther").unsigned_integer(engine - p.kv - p.slot_state - p.prompt);
    w.key("pinned").unsigned_integer(pinned).key("pinnedTables").unsigned_integer(p.pinned_tables);
    w.key("pinnedExperts").unsigned_integer(p.pinned_experts);
    w.key("pinnedBuffers").unsigned_integer(pinned - p.pinned_tables);
    w.key("freeShare").unsigned_integer(p.free);
    w.key("context").integer(p.context).key("contextAsked").integer(p.asked).key("slots").integer(p.slots);
    w.key("snapshots").integer(p.snapshots).key("kvTokens").unsigned_integer(p.kv_tokens).key("kvPool").boolean(p.kv_pool);
    w.key("promptChunk").integer(p.prompt_chunk).key("bytesPerToken").unsigned_integer(p.per_token);
    w.key("why").string(p.note);
    w.end_object();
    out.resize(w.ok() ? w.size() : 0);
    return out;
}

Result<Need> plan(const Start& start) {
    const auto log = log_to(start.host);
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    const auto v = vision_settings(*start.options);
    if (!v) return std::unexpected(v.error());
    const auto vision = vision_memory(start.folder, *v);
    if (!vision) return std::unexpected(vision.error());
    const auto machine = gpu::system_memory(start.freed);
    if (!machine) return fail(Fault::busy, "{}", machine.error().message);

    // The memory as the engine will find it when it fits its context: the CUDA context and the image encoder are there.
    const uint64_t context = start.device ? 0 : kContextBytes;
    const uint64_t used = machine->share_used + context + vision->device + (machine->unified ? vision->pinned : 0);
    fp4::nano::FitMemory memory;
    memory.unified = machine->unified;
    memory.share = machine->share;
    memory.used = used;
    memory.cuda_free = machine->share > used ? machine->share - used : 0;
    const auto p = fp4::nano::plan_start(*s, memory);
    if (!p) return std::unexpected(p.error());
    // It is about the memory there is now, not about the options.
    if (!p->ok) return fail(Fault::busy, "{}", p->error);
    if (p->pinned_experts)
        if (const std::string why = fp4::nano::experts_host_short(*machine, p->pinned + vision->pinned, p->pinned_experts); !why.empty())
            return fail(Fault::busy, "{}", why);

    Need n;
    n.device_fixed = p->weights + p->stage + p->engine - p->kv + vision->device + context;
    n.pool_want = p->kv;
    n.pool_per_token = p->per_token * static_cast<uint64_t>(p->slots);
    n.pool_min = std::min<uint64_t>(p->kv, n.pool_per_token * fp4::nano::kFitMin);
    if (s->ctx_strict) n.pool_min = p->kv;
    if (p->kv_pool) n.pool_per_token = p->per_token, n.pool_min = std::min<uint64_t>(p->kv, p->per_token * fp4::nano::kFitMin);
    n.pinned = p->pinned + vision->pinned;
    n.context = p->context, n.slots = p->slots;
    n.abilities = kAbilities;
    n.abilities.pictures = v->on;
    n.detail = detail(*p, *vision, p->engine + context);
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    const auto v = vision_settings(*start.options);
    if (!v) return std::unexpected(v.error());
    auto log = log_to(start.host);
    std::unique_ptr<CacheTrace> trace;
    if (const std::string_view file = start.options->text("cache-trace"); !file.empty()) {
        auto t = CacheTrace::open(file, static_cast<const NanoFront&>(*start.front).tokenizer());
        if (!t) return std::unexpected(t.error());
        trace = std::move(*t);
    }
    // The encoder first: the engine fits its context to what is left.
    std::unique_ptr<Vision> vision;
    if (v->on) {
        auto encoder = open_encoder(s->model_dir, *v);
        if (!encoder)
            return fail(encoder.error().fault, "the image encoder did not start: {} (--no-vision starts without it, for text only)",
                        encoder.error().message);
        vision = std::make_unique<Vision>(std::move(*encoder), start.turns);
        fp4::log_info("image encoder: {}", vision->description());
    }
    return open_engine(std::move(*s), *start.front, std::move(vision), std::move(trace), std::move(log));
}

const Kernel kernel = {
    .name = "nano5",
    .version = kVersion,
    .commit = kCommit,
    .options = options(),
    .gpu = &fp4::gpu::kNvidia,
    .runs_on = runs_on,
    .probe = probe,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace nano5

NIBBLER_KERNEL(nano5::kernel)
