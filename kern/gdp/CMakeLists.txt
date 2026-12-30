# nano5_kern_gdp: the core of a GDP (Gated DeltaProduct) layer between its input projections and wo: convolution, SiLU, q/k
# norm, gates, three delta-rule updates per token, gated RMSNorm. --fmad=false: the bits must not depend on how the
# compiler contracts; wanted fusions are written as __fmaf_rn.
add_library(nano5_kern_gdp STATIC gdp.cu gdp.h)
target_link_libraries(nano5_kern_gdp PUBLIC CUDA::cudart_static)
target_compile_options(nano5_kern_gdp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
