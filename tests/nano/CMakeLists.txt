# Tests of the engine; the first lines of each file say what it checks and what it takes. Those of the first group need no
# GPU (some the tokenizer); the others load the model or some of its layers, or only run kernels on made-up numbers.
foreach(name ctx_fit_test row_price_test slot_pick_test shelf_test setup_test views_test corpus_test)
    add_executable(nano5_${name} ${name}.cpp)
    target_link_libraries(nano5_${name} PRIVATE nano5_text nib_nvidia)
endforeach()

foreach(name load_check golden long_check engine_test spec_test cache_test ahead_test diskcache_test snap_test pool_test pack_test slots
             copy_test screen_test argmax_p_test expert_cache_test host_experts fuse_test s2_test w1_a4 w2_sparse w2_sum kl rows graph_reads_test)
    add_executable(nano5_${name} ${name}.cpp)
    target_link_libraries(nano5_${name} PRIVATE nano5_engine)
endforeach()

add_executable(nano5_graph_reuse_test graph_reuse_test.cu)
target_link_libraries(nano5_graph_reuse_test PRIVATE nano5_engine)
