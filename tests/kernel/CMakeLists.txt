# What faces the server (kernel/), as a library: the tests see the classes behind the kernel file's one function.
add_library(nano5_kernel_parts STATIC ../../kernel/kernel.cpp ../../kernel/settings.cpp ../../kernel/front.cpp
            ../../kernel/engine.cpp ../../kernel/vision.cpp ../../kernel/encoder.cpp ../../kernel/cache_trace.cpp)
target_link_libraries(nano5_kernel_parts PUBLIC nano5_engine nano5_media nano5_vision nib_kernel)

# kernel_tests: the GPUs and folders it accepts, the options, prompts and replies as the server's events.
# pictures_tests: prompts with pictures, and the picture cache with an encoder on the processor. Both without a GPU.
# reopen_tests: the model loaded twice, with the same replies, with drafts and without. GPU.
foreach(name kernel_tests pictures_tests reopen_tests)
    add_executable(nano5_${name} ${name}.cpp)
    target_link_libraries(nano5_${name} PRIVATE nano5_kernel_parts)
    target_compile_definitions(nano5_${name} PRIVATE FP4_REPO_DIR="${NANO5_DIR}")
endforeach()
