# kern_prod_tests: the matrix products against a float64 sum on the model's own matrices, every row count and launch shape
# with the same bits, speed. GPU.
add_executable(nano5_kern_prod_tests prod_tests.cu tensors.cpp kt.h)
target_link_libraries(nano5_kern_prod_tests PRIVATE nano5_kern_prod nano5_model)
target_compile_options(nano5_kern_prod_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
