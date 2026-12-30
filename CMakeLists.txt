# The Mistral 5 Nano (NemoChonk Nano 95B A7B) kernel for NVIDIA's Blackwell chips with unified memory (N1X, GB10). Built as
# part of Nibbler, from kernels/<this folder> (its docs/write-a-kernel.md). Every folder is a library; #include
# paths start here.
#
# The tests are not part of the default build: the target nano5_tests builds them all.
if(NIBBLER_X64)
    message(STATUS "kernels/nano5 is left out: the chips it runs on have Arm processors")
    return()
endif()
nibbler_needs_cuda()
set(NANO5_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(CMAKE_CUDA_ARCHITECTURES "121a-real")
include_directories(BEFORE ${NANO5_DIR})

foreach(part text chat model load kern/prod kern/gdp kern/dsa media vision nano)
    add_subdirectory(${part})
endforeach()

set(tests "")
foreach(part run kernel text chat media load kern/prod kern/gdp kern/dsa vision nano)
    add_subdirectory(tests/${part} EXCLUDE_FROM_ALL)
    get_property(found DIRECTORY tests/${part} PROPERTY BUILDSYSTEM_TARGETS)
    list(APPEND tests ${found})
endforeach()
add_custom_target(nano5_tests DEPENDS ${tests})

# The version in the server's status; asked again after every commit.
execute_process(COMMAND git -C ${NANO5_DIR} rev-parse --short HEAD
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
if(NOT failed)
    execute_process(COMMAND git -C ${NANO5_DIR} rev-parse --path-format=absolute --git-path logs/HEAD
                    OUTPUT_VARIABLE log OUTPUT_STRIP_TRAILING_WHITESPACE)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${log})
endif()

nibbler_kernel(nano5
    SOURCES kernel/kernel.cpp kernel/settings.cpp kernel/front.cpp kernel/engine.cpp kernel/vision.cpp kernel/encoder.cpp
            kernel/cache_trace.cpp kernel/cache_trace.h kernel/settings.h kernel/front.h kernel/engine.h kernel/vision.h kernel/version.h
    LIBRARIES nano5_engine nano5_media nano5_vision)
if(NOT failed)
    target_compile_definitions(kernel_nano5 PRIVATE NANO5_COMMIT="${commit}")
endif()
