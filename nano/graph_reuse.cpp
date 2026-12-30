// See graph_reuse.h.
#include "nano/graph_reuse.h"

namespace fp4::nano {

cudaError_t GraphReuse::shape(cudaGraph_t g, GraphShape& out) {
    out.nodes = 0;
    out.clusters.clear();
    if (const cudaError_t e = cudaGraphGetNodes(g, nullptr, &out.nodes); e != cudaSuccess || !by_clusters || !out.nodes) return e;
    nodes_.resize(out.nodes);
    if (const cudaError_t e = cudaGraphGetNodes(g, nodes_.data(), &out.nodes); e != cudaSuccess) return e;
    out.clusters.resize(out.nodes);
    for (size_t i = 0; i < out.nodes; ++i) {
        cudaGraphNodeType type{};
        if (const cudaError_t e = cudaGraphNodeGetType(nodes_[i], &type); e != cudaSuccess) return e;
        if (type != cudaGraphNodeTypeKernel) continue;
        cudaLaunchAttributeValue v{};
        if (const cudaError_t e = cudaGraphKernelNodeGetAttribute(nodes_[i], cudaLaunchAttributeClusterDimension, &v); e != cudaSuccess) return e;
        out.clusters[i] = v.clusterDim.x | v.clusterDim.y << 8 | v.clusterDim.z << 16;   // 8 or so at most in each
    }
    return cudaSuccess;
}

cudaError_t GraphReuse::take(cudaGraphExec_t& x, GraphShape& was, cudaGraph_t g, const GraphShape& now, bool& built) {
    built = false;
    if (x) {
        cudaGraphExecUpdateResultInfo info{};
        if (was == now && cudaGraphExecUpdate(x, g, &info) == cudaSuccess) return cudaSuccess;
        (void)cudaGetLastError();   // the same shape by our measure, but other kernels
        cudaGraphExecDestroy(x);
        x = nullptr;
    }
    built = true;
    const cudaError_t e = cudaGraphInstantiate(&x, g, 0);
    if (e != cudaSuccess) x = nullptr;
    was = now;
    return e;
}

}  // namespace fp4::nano
