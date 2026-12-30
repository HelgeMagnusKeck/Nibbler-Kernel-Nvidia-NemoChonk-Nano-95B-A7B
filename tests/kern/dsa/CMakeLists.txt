# kern_dsa_tests: the attention kernels against a float64 reference, the exact 2,048 best positions, a prompt against
# single steps bit for bit, times. GPU, no model files.
add_executable(nano5_kern_dsa_tests kern_dsa_tests.cu)
target_link_libraries(nano5_kern_dsa_tests PRIVATE nano5_kern_dsa nano5_kern_prod)
target_compile_options(nano5_kern_dsa_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
