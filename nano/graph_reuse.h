// A CUDA graph that is captured again for every launch: its exec takes the new capture by an update, which is cheaper than
// building one. An update is right only for a graph of the same shape, and the driver does not notice every difference.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp4::nano {

struct GraphShape {
    size_t nodes = 0;
    std::vector<uint32_t> clusters;   // the cluster size of every node, 0 without one; empty when GraphReuse does not look
    bool operator==(const GraphShape&) const = default;
};

class GraphReuse {
public:
    // cudaGraphExecUpdate of driver 580 (the DGX Spark's) returns success for a kernel whose cluster size changed and
    // goes on with the old one: the kernel runs with other clusters than it was launched for, or without some of its
    // blocks. The size may be the launch's or the kernel's own (__cluster_dims__): kernels.cu's rw8_kernel takes prompts of up
    // to 32 rows, rw_kernel longer ones, in graphs with as many nodes. true: such a graph has another shape. The drivers for Windows on this chip are newer and do it right.
#ifdef _WIN32
    bool by_clusters = false;
#else
    bool by_clusters = true;
#endif
    cudaError_t shape(cudaGraph_t g, GraphShape& out);

    // `x`, null or built from a graph of shape `was`, takes g of shape `now`: updated if the shapes are the same, else
    // (or when the driver refuses) built anew, `built` true. On an error x is null.
    static cudaError_t take(cudaGraphExec_t& x, GraphShape& was, cudaGraph_t g, const GraphShape& now, bool& built);

private:
    std::vector<cudaGraphNode_t> nodes_;
};

}  // namespace fp4::nano
