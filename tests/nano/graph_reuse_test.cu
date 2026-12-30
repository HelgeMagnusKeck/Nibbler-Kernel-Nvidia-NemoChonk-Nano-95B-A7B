// graph_reuse_test.cu - nano5_graph_reuse_test: an exec that takes one captured graph after another (nano/graph_reuse.h)
// while the kernels' grid, cluster size and arguments change, the size given at the launch or fixed in the kernel. Every block writes what it was launched as; that must be
// what the capture asked for, and an exec must be built anew exactly when a cluster size changed. No model. GPU.
//   nano5_graph_reuse_test [--plain]
// --plain: cluster sizes are not looked at, as on Windows; prints what this driver makes of it and exits with 0.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "nano/graph_reuse.h"

namespace {

using fp4::nano::GraphReuse;
using fp4::nano::GraphShape;

constexpr int kKernels = 12, kMaxGrid = 32, kFields = 4;   // per block: runs, grid, cluster size, argument

constexpr int kFixed = -8;   // report8: __cluster_dims__(8)

struct Step {
    int grid, cluster;       // of every second kernel; the others have a grid of 5 and no cluster. kFixed: the kernel's own
    bool built;              // with the rule: whether the exec must be a new one
};
constexpr Step kSteps[] = {{8, 2, true}, {24, 2, false}, {24, 4, true}, {8, 4, false}, {32, 8, true}, {9, 0, true},
                           {17, 0, false}, {16, 2, true}, {30, 2, false}, {6, 0, true}, {32, 4, true}, {4, 4, false},
                           {24, kFixed, true}, {32, kFixed, false}, {9, 0, true}, {16, kFixed, true}, {16, 2, true}};

bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}

__device__ void put(int* out, int argument) {
    if (threadIdx.x) return;
    int* const o = out + kFields * blockIdx.x;
    atomicAdd(o, 1);
    o[1] = static_cast<int>(gridDim.x);
    o[2] = static_cast<int>(__clusterSizeInBlocks());
    o[3] = argument;
}

__global__ void report(int* out, int argument) { put(out, argument); }
__global__ void __cluster_dims__(8, 1, 1) report8(int* out, int argument) { put(out, argument); }

cudaError_t launch(cudaStream_t s, int* out, int grid, int cluster, bool early, int argument) {
    cudaLaunchAttribute at[2]{};
    unsigned n = 0;
    if (cluster > 0) {
        at[n].id = cudaLaunchAttributeClusterDimension;
        at[n].val.clusterDim.x = static_cast<unsigned>(cluster);
        at[n].val.clusterDim.y = at[n].val.clusterDim.z = 1;
        ++n;
    }
    if (early) at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization, at[n].val.programmaticStreamSerializationAllowed = 1, ++n;
    cudaLaunchConfig_t c{};
    c.gridDim = dim3(static_cast<unsigned>(grid));
    c.blockDim = dim3(32);
    c.stream = s;
    c.attrs = at;
    c.numAttrs = n;
    return cudaLaunchKernelEx(&c, cluster == kFixed ? report8 : report, out, argument);
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool plain = argc > 1 && !std::strcmp(argv[1], "--plain");
    constexpr size_t kInts = static_cast<size_t>(kKernels) * kMaxGrid * kFields;
    cudaStream_t s = nullptr;
    int* out = nullptr;
    if (!ok(cudaStreamCreate(&s), "stream") || !ok(cudaMalloc(&out, kInts * sizeof(int)), "memory")) return 1;
    std::vector<int> got(kInts);
    GraphReuse reuse;
    reuse.by_clusters = !plain;
    int wrong = 0, rebuilt_wrong = 0, launches = 0;
    for (const bool early : {false, true}) {
        cudaGraphExec_t x = nullptr;
        GraphShape was, now;
        for (const Step& st : kSteps) {
            const int tag = 1000 * ++launches;
            const auto grid = [&](int k) { return k % 2 ? 5 : st.grid; };
            const auto cluster = [&](int k) { return k % 2 ? 0 : st.cluster; };
            if (!ok(cudaMemsetAsync(out, 0, kInts * sizeof(int), s), "clear")) return 1;
            if (!ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture")) return 1;
            for (int k = 0; k < kKernels; ++k)
                if (!ok(launch(s, out + k * kMaxGrid * kFields, grid(k), cluster(k), early, tag + k), "launch")) return 1;
            cudaGraph_t g = nullptr;
            bool built = false;
            if (!ok(cudaStreamEndCapture(s, &g), "capture") || !ok(reuse.shape(g, now), "shape") ||
                !ok(GraphReuse::take(x, was, g, now, built), "take") || !ok(cudaGraphDestroy(g), "destroy") ||
                !ok(cudaGraphLaunch(x, s), "graph launch") || !ok(cudaStreamSynchronize(s), "graph run") ||
                !ok(cudaMemcpy(got.data(), out, kInts * sizeof(int), cudaMemcpyDeviceToHost), "read"))
                return 1;
            int bad = 0;
            for (int k = 0; k < kKernels; ++k)
                for (int b = 0; b < kMaxGrid; ++b) {
                    const int* const o = &got[static_cast<size_t>(k * kMaxGrid + b) * kFields];
                    const bool in = b < grid(k);
                    bad += o[0] != (in ? 1 : 0) || (in && (o[1] != grid(k) || o[2] != std::max(1, std::abs(cluster(k))) || o[3] != tag + k));
                }
            wrong += bad != 0;
            const bool other = !plain && built != st.built;
            rebuilt_wrong += other;
            std::printf("%s: grid %2d, cluster %d%s: %s, %d blocks not as launched\n", bad || other ? "WRONG" : "ok", st.grid, st.cluster,
                        early ? ", early start" : "", built ? "built" : "updated", bad);
        }
        if (!ok(cudaGraphExecDestroy(x), "destroy")) return 1;
    }

    // What looking at the clusters costs for a graph as large as a prompt chunk's
    cudaGraph_t g = nullptr;
    GraphShape now;
    if (!ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture")) return 1;
    for (int k = 0; k < 1000; ++k)
        if (!ok(launch(s, out, 8, k % 2 ? 2 : 0, true, k), "launch")) return 1;
    if (!ok(cudaStreamEndCapture(s, &g), "capture")) return 1;
    double us = 1e9;
    for (int i = 0; i < 20; ++i) {
        const auto t = std::chrono::steady_clock::now();
        if (!ok(reuse.shape(g, now), "shape")) return 1;
        us = std::min(us, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count());
    }
    (void)cudaGraphDestroy(g);
    std::printf("the shape of a graph of %zu kernels: %.0f us\n", now.nodes, us);
    (void)cudaFree(out);
    (void)cudaStreamDestroy(s);
    if (plain) return std::printf("without the rule: %d of %d launches wrong with this driver\n", wrong, launches), 0;
    std::printf("%s: %d of %d launches wrong, %d updated or built where it should be the other\n", wrong + rebuilt_wrong ? "FAIL" : "PASS",
                wrong, launches, rebuilt_wrong);
    return wrong + rebuilt_wrong ? 1 : 0;
}
