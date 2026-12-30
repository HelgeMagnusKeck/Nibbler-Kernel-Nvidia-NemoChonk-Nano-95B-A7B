# nano5_kern_prod: the matrix products (BF16, NVFP4 in fragment order, int8 rows, two-term FP4 rows) for 1..32 rows and for
# prompt chunks, as host launches (prod.h, k8.h, mx8.h) and as device building blocks for other kernels (prod_core.cuh).
# --fmad=false: no device code may contract differently in two kernels.
add_library(nano5_kern_prod STATIC prod.cu layout.cpp k8.cu k8tma.cu mx8.cu a4.cu a4_tiles.cu prod.h prod_core.cuh tile_core.cuh ptx.cuh tma.cuh
    k8.h k8_core.cuh mx8.h a4.cuh)
target_link_libraries(nano5_kern_prod PUBLIC CUDA::cudart_static)
target_compile_options(nano5_kern_prod PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
