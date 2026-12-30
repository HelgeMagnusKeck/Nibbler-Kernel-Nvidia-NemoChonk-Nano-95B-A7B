// graph_reads_test.cpp - nano5_graph_reads_test: short prompts of many lengths, one after another, read as graphs that are
// updated from prompt to prompt (Forward::prompt_graph_rows) and kernel by kernel; then longer ones with the recurrent
// layers' pairs of kernels as graphs (Forward::qgdp4) and without. The logits behind every prompt must have the same bits.
// Where a driver updates graphs wrongly this shows it. NANO5_TRUNK4_FILE adds the 4-bit layers, which qgdp4 needs. GPU.
//   nano5_graph_reads_test [--clusters 0|1] [--stored 1]
// It reads as the system does it (graph_reuse.h by_clusters) and, where that is without a look at the clusters, also with
// one. --clusters: only so. --stored 1: the model without the options for speed, whose kernels are others.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "names.h"
#include "sdk/nvidia/device.h"
#include "sdk/nvidia/stream.h"
#include "nano/dims.h"
#include "nano/forward.h"
#include "nano/weights.h"
#include "tests/devdirs.h"

using namespace fp4;

namespace {

struct Reads {
    std::vector<uint64_t> bits;   // of the logits, per length
    std::vector<double> ms;
};

// Reads a prompt of every length, each from an empty conversation.
bool read_all(nano::Forward& F, std::span<const int32_t> ids, std::span<const int> lengths, Reads& out) {
    std::vector<float> logits(static_cast<size_t>(nano::kVocab));
    for (const int n : lengths) {
        if (auto r = F.reset(); !r) return std::printf("FAIL reset: %s\n", r.error().message.c_str()), false;
        if (cudaStreamSynchronize(F.stream()) != cudaSuccess) return std::printf("FAIL reset\n"), false;
        const auto t = std::chrono::steady_clock::now();
        if (auto r = F.run_snap(0, ids.first(static_cast<size_t>(n)), 1, {}); !r) return std::printf("FAIL prompt of %d: %s\n", n, r.error().message.c_str()), false;
        if (cudaStreamSynchronize(F.stream()) != cudaSuccess) return std::printf("FAIL prompt of %d\n", n), false;
        out.ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        if (cudaMemcpy(logits.data(), F.logits(), logits.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return std::printf("FAIL logits\n"), false;
        uint64_t h = 1469598103934665603ull;
        for (const float v : logits) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            h = (h ^ u) * 1099511628211ull;
        }
        out.bits.push_back(h);
    }
    return true;
}

double median(std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

int compare(const char* what, std::span<const int> lengths, const Reads& without, const Reads& with) {
    int differ = 0;
    for (size_t i = 0; i < lengths.size(); ++i)
        if (without.bits[i] != with.bits[i]) std::printf("  %s: a prompt of %d tokens DIFFERS\n", what, lengths[i]), ++differ;
    std::printf("%s: %zu of %zu prompts with the same bits; median read %.2f ms without, %.2f ms with graphs\n", what, lengths.size() - static_cast<size_t>(differ),
                lengths.size(), median(without.ms), median(with.ms));
    return differ;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int clusters = -1;
    bool stored = false;
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--clusters")) clusters = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--stored")) stored = std::atoi(argv[++i]) != 0;
    auto dev = gpu::start();
    if (!dev) return std::printf("FAIL %s\n", dev.error().message.c_str()), 1;
    const char* const side = std::getenv("NANO5_TRUNK4_FILE");
    const bool four = side && *side && !stored;
    nano::PlanOptions po;
    po.end_block = 40, po.head = 1, po.trunk8 = po.moe_sparse = !stored;
    if (four) po.trunk4 = static_cast<unsigned>(nano::parse_trunk4("gdp,dsa,dense,shared")), po.trunk4_file = side;
    nano::ForwardOptions fo;
    fo.max_chunk = 4096, fo.max_context = 8192, fo.max_logit_rows = 1;
    fo.prompt_a8 = stored ? 0 : 2, fo.prompt_moe4 = fo.moe_sparse = fo.kv8 = !stored, fo.prompt_t4x2 = four;
    auto plan = nano::make_plan(fp4::model::dev_model_dir(), po);
    if (!plan) return std::printf("FAIL %s\n", plan.error().message.c_str()), 1;
    auto arena = gpu::Arena::create(plan->device_bytes() + nano::Forward::device_bytes(fo));
    if (!arena) return std::printf("FAIL %s\n", arena.error().message.c_str()), 1;
    auto stream = gpu::Stream::create();
    if (!stream) return std::printf("FAIL %s\n", stream.error().message.c_str()), 1;
    auto weights = nano::load(std::move(*plan), **arena, stream->get());
    if (!weights) return std::printf("FAIL load: %s\n", weights.error().message.c_str()), 1;
    auto forward = nano::Forward::create(**weights, **arena, fo, stream->get());
    if (!forward) return std::printf("FAIL %s\n", forward.error().message.c_str()), 1;
    nano::Forward& F = **forward;

    std::vector<int32_t> ids(4096);
    uint64_t s = 88172645463325252ull;
    for (int32_t& id : ids) s ^= s << 13, s ^= s >> 7, s ^= s << 17, id = 1000 + static_cast<int32_t>(s % 60000);
    // Up and down, so that the chunks around every change of a kernel's form follow each other in both orders
    std::vector<int> brief, longer;
    for (int n = 1; n <= 512; n += n < 40 ? 3 : 19) brief.push_back(n);
    for (size_t i = brief.size(); i-- > 0;) brief.push_back(brief[i]);
    for (const int n : {24, 126, 24, 339, 7, 512, 33, 118, 65, 243}) brief.push_back(n);
    for (const int n : {600, 1500, 520, 4096, 900, 2048, 600, 3000, 513, 1024}) longer.push_back(n);

    std::vector<bool> ways;   // by_clusters
    if (clusters >= 0) ways = {clusters != 0};
    else if (F.graph_reuse.by_clusters) ways = {true};
    else ways = {false, true};
    Reads a, c;
    F.qgdp4 = false, F.prompt_graph_rows = 0;
    if (!read_all(F, ids, brief, a) || !read_all(F, ids, longer, c)) return 1;
    int differ = 0;
    for (const bool way : ways) {
        F.graph_reuse.by_clusters = way;
        F.qgdp4 = false, F.prompt_graph_rows = 512;
        const long long updates = F.prompt_graph_updates, builds = F.prompt_graph_builds;
        Reads b, d, e;
        if (!read_all(F, ids, brief, b)) return 1;
        std::printf("cluster sizes %s: %lld graphs updated, %lld built\n", way ? "looked at" : "not looked at", F.prompt_graph_updates - updates,
                    F.prompt_graph_builds - builds);
        if (F.prompt_graph_updates == updates) return std::printf("FAIL no graph was updated\n"), 1;
        differ += compare("short prompts as graphs", brief, a, b);
        if (!four) continue;
        F.qgdp4 = true;
        if (!read_all(F, ids, longer, d) || !read_all(F, ids, brief, e)) return 1;
        differ += compare("the recurrent layers' pairs as graphs", longer, c, d);
        differ += compare("both", brief, a, e);
    }
    if (!four && !stored) std::printf("the recurrent layers' pairs as graphs: left out, NANO5_TRUNK4_FILE is not set\n");
    std::printf("%s\n", differ ? "FAIL" : "PASS");
    return differ ? 1 : 0;
}
