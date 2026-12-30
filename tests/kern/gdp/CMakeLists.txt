# kern_gdp_tests: the GDP kernels against a float64 reference, a prompt against single steps bit for bit, times. GPU, no
# model files.
add_executable(nano5_kern_gdp_tests kern_gdp_tests.cu)
target_link_libraries(nano5_kern_gdp_tests PRIVATE nano5_kern_gdp nano5_kern_prod)
target_compile_options(nano5_kern_gdp_tests PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
