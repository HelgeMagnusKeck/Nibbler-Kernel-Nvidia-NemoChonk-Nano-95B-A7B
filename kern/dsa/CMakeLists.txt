# nano5_kern_dsa: the core of a sparse attention layer between its input products and wo: the caches of keys, values and
# index keys, index scores in FP8, the exact 2,048 best positions, attention over them, merge. --fmad=false as in
# kern/gdp.
add_library(nano5_kern_dsa STATIC dsa.cu dsa.h pick.cuh sample.h share.cuh)
target_link_libraries(nano5_kern_dsa PUBLIC CUDA::cudart_static)
target_compile_options(nano5_kern_dsa PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
