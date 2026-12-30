# nano5_engine: the engine. params.json and the block plan, the loader (the BF16 trunk as shipped, the routed experts from
# MXFP4 to NVFP4 in kern/prod's fragment order), the kernels of the residual, attention and MoE steps, the forward pass, the
# conversation cache and the scheduler. generate.cpp: one sequence from prompt to last token, for the tools.
add_library(nano5_engine STATIC
    config.cpp weights.cpp graph_reuse.cpp forward.cpp sample.cpp sample_dev.cu engine.cpp kv_pool.cpp disk_store.cpp generate.cpp log.cpp
    expert.cu convert.cu kernels.cu moe_decode.cu moe_prompt.cu moe_sparse.cu moe_sum.cu moe_mk.cu expert_cache.cu a8.cu head_screen.cu
    mx8ref.cu
    config.h dims.h weights.h expert.h convert.h kernels.h moe_decode.h moe_prompt.h moe_w1.cuh moe_used.cuh moe_sparse.h moe_sparse.cuh moe_sum.h moe_mk.h
    expert_cache.h graph_reuse.h a8.h head_screen.h mx8ref.h act.cuh forward.h sample.h sample_dev.h engine.h engine_api.h ctx_fit.h
    row_price.h kv_pool.h disk_store.h generate.h log.h
)
target_link_libraries(nano5_engine PUBLIC nano5_load nano5_kern_prod nano5_kern_gdp nano5_kern_dsa nano5_chat nib_json nano5_text)
target_compile_options(nano5_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
