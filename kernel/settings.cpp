// settings.cpp - this kernel's options and the settings made from them (settings.h).
#include "kernel/settings.h"

#include <algorithm>
#include <filesystem>

#include "kernel/version.h"
#include "media/media.h"
#include "nano/weights.h"
#include "vision/pixtral.h"

namespace nano5 {

using namespace nibbler;

namespace {

namespace fs = std::filesystem;
namespace nano = fp4::nano;

constexpr OptionKind kFlag = OptionKind::flag, kInt = OptionKind::integer, kReal = OptionKind::real, kText = OptionKind::text,
                     kPath = OptionKind::path, kChoice = OptionKind::choice;

constexpr Option kOptions[] = {
    Option{"context", "context",
           "tokens one conversation may have, prompt and reply together; fewer when the memory is short", kInt, "131072"}
        .titled("Context length"),
    Option{"context-strict", "contextStrict",
           "a context that does not fit stops the start instead of becoming a smaller one", kFlag, "off"}
        .titled("Never a shorter context"),
    Option{"slots", "slots", "requests that run at the same time, 1 to 32", kInt, "4"}.titled("Requests at once"),

    Option{"kv-pool", "kvPool", "one pool of memory for all conversations: a long one takes what short ones leave", kFlag,
           "off"}
        .titled("One pool for all conversations"),
    Option{"kv8", "kv8",
           "the conversations in the 8-bit form the model was trained with: 1.75 times as many tokens fit", kFlag,
           "off", {}, true}
        .titled("Conversations in 8 bits"),
    Option{"cache", "cache", "go on from earlier requests' conversations instead of reading everything again", kFlag, "on"}
        .titled("Go on from earlier conversations"),
    Option{"snapshots", "snapshots", "points per slot a conversation can go on from, 0 to 8, 28.4 MB each", kInt, "2"}
        .titled("Resume points per slot"),
    Option{"snap-stride", "snapStride", "such a point every this many tokens of a long prompt too; 0: none", kInt, "0"}
        .titled("Tokens between resume points"),
    Option{"kv-disk-gib", "kvDiskGib", "GiB on the disk for conversations that outlive the server", kReal, "0"}
        .titled("Disk for conversations (GiB)"),
    Option{"cache-trace", "cacheTrace", "a file that gets a line, with some of the conversation's text, whenever a "
           "conversation is read again because the client sent it back changed", kPath}
        .titled("Log of changed conversations"),

    Option{"trunk8", "trunk8", "the layers' matrices in 8 bits", kFlag, "off", {}, true}.titled("Layers in 8 bits"),
    Option{"router8", "router8", "with trunk8: the routers that choose the experts too", kFlag, "off", {}, true}
        .titled("Routers in 8 bits"),
    Option{"head8", "head8", "the output matrix in 8 bits", kFlag, "off", {}, true}.titled("Output matrix in 8 bits"),
    Option{"head-screen", "headScreen",
           "with head8: a 4-bit pass over the vocabulary, then the tokens that can still win exactly, this many at a time "
           "(16384); 0: off", kInt, "0"}
        .titled("Tokens at a time after the first vocabulary pass"),
    Option{"trunk4", "trunk4", "matrices in 4 bits: all, or some of gdp,dsa,dense,shared,latent,mtp", kText, {}, {}, true}
        .titled("Layers in 4 bits"),
    Option{"trunk4-file", "trunk4File", "with trunk4: a side file with calibrated 4-bit values", kPath, {}, {}, true}
        .titled("File of the 4-bit layers"),
    Option{"trunk4-skip", "trunk4Skip", "with trunk4: blocks that stay as they are, such as 0-2,12,38-39", kText, {}, {},
           true}
        .titled("Layers that stay as they are"),
    Option{"moe-sparse", "moeSparse", "the experts read only the units in use: faster replies", kFlag, "off", {}, true}
        .titled("Only the expert units in use"),
    Option{"expert-s2", "expertS2", "with moe-sparse: the experts' scales in 2 bits, the same numbers in 4.6 GiB less",
           kFlag, "on"}
        .titled("Smaller expert scales"),
    Option{"experts-host-gib", "expertsHostGib",
           "with moe-sparse: GiB of the least used experts in pinned RAM, which leaves more for the context", kReal, "0"}
        .titled("Experts in RAM (GiB)"),
    Option{"experts-cache-gib", "expertsCacheGib", "with experts-host-gib: GiB of GPU memory for copies of those in use",
           kReal, "0"}
        .titled("GPU copies of those experts (GiB)"),

    Option{"prompt-chunk", "promptChunk",
           "tokens of a prompt read in one go, to 16384; 0: 8192, or 4096 when the memory is short", kInt, "0"}
        .titled("Tokens read in one go"),
    Option{"prompt-budget", "promptBudget",
           "tokens of a prompt read between two rounds of other requests; 0: a whole chunk", kInt, "0"}
        .titled("Tokens read beside other replies"),
    Option{"prompt-a8", "promptA8",
           "with trunk8: read prompts in 8 bits, 1 with a scale per token, 2 with one per 32 values", kChoice, "0", "0|1|2",
           true}
        .titled("Prompts in 8 bits"),
    Option{"prompt-moe4", "promptMoe4", "read prompts with the experts' inputs in 4 bits", kFlag, "off", {}, true}
        .titled("Prompts: expert inputs in 4 bits"),
    Option{"prompt-t4x2", "promptT4x2", "with trunk4: read prompts with the inputs of those matrices in 4 bits", kFlag,
           "off", {}, true}
        .titled("Prompts: layer inputs in 4 bits"),
    Option{"prompt-gdpc", "promptGdpc", "read prompts with the recurrent layers in steps of 16 tokens", kFlag, "off", {},
           true}
        .titled("Prompts: recurrent layers in steps"),
    Option{"prompt-dsa8", "promptDsa8", "with kv8: read prompts with the attention in 8 bits", kFlag, "off", {}, true}
        .titled("Prompts: attention in 8 bits"),

    Option{"mtp", "mtp", "tokens the model's own draft layer proposes per round, 0 to 3", kInt, "0"}
        .titled("Drafts from the model"),
    Option{"mtp-hot", "mtpHot", "with mtp: drafts from this many frequent tokens only (32768); 0: from all", kInt, "0"}
        .titled("Tokens the drafts choose from"),
    Option{"mtp-auto", "mtpAuto", "with mtp: as many drafts per round as their probabilities pay for", kFlag, "off"}
        .titled("As many drafts as pay"),
    Option{"mtp-sample", "mtpSample",
           "with mtp: draw the drafts of replies with a temperature; a seed then gives another text", kFlag, "off", {},
           true}
        .titled("Drawn drafts"),
    Option{"copy", "copy", "tokens a round may check while a reply repeats earlier text, 2 to 32; 0: off", kInt, "0"}
        .titled("Longest draft from the text"),
    Option{"copy-wide", "copyWide", "with copy 16 or more: up to this many while a long copy holds", kChoice, "0",
           "0|64|128"}
        .titled("Longest draft of a long copy"),
    Option{"copy-corpus", "copyCorpusMib",
           "with copy: MiB of earlier requests' text to draft from; users can tell by the speed what others wrote", kInt,
           "0"}
        .titled("Drafts from earlier requests (MiB)"),

    Option{"vision", "vision", "read pictures; without it the model takes 0.8 GiB of GPU memory and 3.3 GiB of RAM less",
           kFlag, "on"}
        .titled("Pictures"),
    Option{"image-size", "imageSize", "larger pictures are scaled down to this many pixels on the longer side, 28 to 1540",
           kInt, "1540"}
        .titled("Largest picture (pixels per side)"),
    Option{"image-cache-mib", "imageCacheMib", "MiB of RAM for pictures already read, 6 KiB per token", kInt, "256"}
        .titled("Memory for pictures (MiB)"),

    Option{"unknown-calls-as-text", "unknownCallsAsText",
           "a call to a function the request does not offer is part of the answer's text", kFlag, "off"}
        .titled("Unknown calls as text"),
};

Result<> between(std::string_view name, double v, double low, double high) {
    if (v >= low && v <= high) return {};
    return fail("{} is {:.15g}: {:.15g} to {:.15g} are possible", name, v, low, high);
}

uint64_t bytes_of(double gib) { return static_cast<uint64_t>(gib * (1 << 30)); }

}  // namespace

std::span<const Option> options() { return kOptions; }

int64_t VisionSettings::patch_rows() const { return std::max<int64_t>(fp4::media::pixtral_max_patch_rows(image_size), 4); }

Result<VisionSettings> vision_settings(const Options& o) {
    VisionSettings v;
    v.on = o.flag("vision");
    NIBBLER_TRY(between("image-size", static_cast<double>(o.integer("image-size")), 28, fp4::media::kPixtralImageSize));
    NIBBLER_TRY(between("image-cache-mib", static_cast<double>(o.integer("image-cache-mib")), 16, 65536));
    v.image_size = static_cast<int>(o.integer("image-size"));
    v.cache_rows = (o.integer("image-cache-mib") << 20) / (kRowWidth * 2);
    return v;
}

Result<VisionMemory> vision_memory(std::string_view folder, const VisionSettings& s) {
    if (!s.on) return VisionMemory{};
    const auto need = fp4::vision::pixtral_need(fs::path(std::u8string(folder.begin(), folder.end())),
                                                static_cast<int>(s.patch_rows()));
    if (!need) return std::unexpected(need.error());
    return VisionMemory{need->device, need->pinned + static_cast<uint64_t>(s.cache_rows) * kRowWidth * 2};
}

Result<nano::EngineOptions> settings(const Start& start) {
    const Options& o = *start.options;
    const auto whole = [&](std::string_view name) { return static_cast<int>(o.integer(name)); };
    struct Range {
        std::string_view name;
        int64_t low, high;
    };
    for (const Range& r : {Range{"context", 2, 1 << 21}, Range{"slots", 1, 32}, Range{"snapshots", 0, 8},
                           Range{"snap-stride", 0, 1 << 21}, Range{"head-screen", 0, 262144}, Range{"prompt-chunk", 0, 16384},
                           Range{"prompt-budget", 0, 1 << 21}, Range{"mtp", 0, 3}, Range{"mtp-hot", 0, 262144}, Range{"copy", 0, 32},
                           Range{"copy-corpus", 0, 4096}})
        NIBBLER_TRY(between(r.name, static_cast<double>(o.integer(r.name)), static_cast<double>(r.low), static_cast<double>(r.high)));
    NIBBLER_TRY(between("kv-disk-gib", o.real("kv-disk-gib"), 0, 65536));
    NIBBLER_TRY(between("experts-host-gib", o.real("experts-host-gib"), 0, 1024));
    NIBBLER_TRY(between("experts-cache-gib", o.real("experts-cache-gib"), 0, 1024));

    nano::EngineOptions s;
    s.turns = start.turns;
    s.model_dir = start.folder;
    s.max_context = whole("context");
    s.ctx_strict = o.flag("context-strict");
    s.slots = whole("slots");
    s.kv_pool = o.flag("kv-pool");
    s.kv8 = o.flag("kv8");
    s.cache = o.flag("cache");
    s.snapshots = whole("snapshots");
    s.snap_stride = whole("snap-stride");
    if (o.real("kv-disk-gib") > 0 && !start.store.empty()) {
        s.kv_disk_dir = start.store;
        s.kv_disk_gib = o.real("kv-disk-gib");
    }

    s.trunk8 = o.flag("trunk8");
    s.router8 = o.flag("router8");
    s.head8 = o.flag("head8");
    s.head_screen = whole("head-screen");
    const int groups = nano::parse_trunk4(o.text("trunk4"));
    if (groups < 0)
        return fail("trunk4 is '{}': it takes gdp, dsa, dense, shared, latent and mtp, with commas, or all", o.text("trunk4"));
    s.trunk4 = static_cast<unsigned>(groups);
    const long long skip = nano::parse_blocks(o.text("trunk4-skip"));
    if (skip < 0)
        return fail("trunk4-skip is '{}': it takes blocks from 0 to 39 and ranges of them, with commas", o.text("trunk4-skip"));
    s.trunk4_skip = static_cast<uint64_t>(skip);
    s.trunk4_file = o.text("trunk4-file");
    s.moe_sparse = o.flag("moe-sparse");
    s.expert_s2 = o.flag("expert-s2");
    if (o.real("experts-cache-gib") > 0 && o.real("experts-host-gib") <= 0)
        return fail("experts-cache-gib keeps copies of the experts that experts-host-gib puts in RAM: it needs that option");
    s.experts_host = bytes_of(o.real("experts-host-gib"));
    s.experts_cache = bytes_of(o.real("experts-cache-gib"));

    s.prompt_chunk = whole("prompt-chunk");
    s.prompt_budget = whole("prompt-budget");
    s.prompt_a8 = o.text("prompt-a8") == "2" ? 2 : o.text("prompt-a8") == "1" ? 1 : 0;
    s.prompt_moe4 = o.flag("prompt-moe4");
    s.prompt_t4x2 = o.flag("prompt-t4x2");
    s.prompt_gdpc = o.flag("prompt-gdpc");
    s.prompt_dsa8 = o.flag("prompt-dsa8");

    s.mtp = whole("mtp");
    s.mtp_hot = whole("mtp-hot");
    s.mtp_auto = o.flag("mtp-auto");
    s.mtp_sample = o.flag("mtp-sample");
    s.copy = whole("copy");
    s.copy_wide = o.text("copy-wide") == "128" ? 128 : o.text("copy-wide") == "64" ? 64 : 0;
    s.copy_corpus_mib = whole("copy-corpus");
    s.version = kVersion;
    return s;
}

}  // namespace nano5
