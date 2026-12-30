# The picture encoder: its weights from the checkpoint, every step on kernels of its own (the products in gemm.cu).
add_library(nano5_vision STATIC pixtral.cpp pixtral_kernels.cu gemm.cu pixtral.h pixtral_kernels.h kernels.h)
target_link_libraries(nano5_vision PUBLIC nib_nvidia nano5_model nib_json)
