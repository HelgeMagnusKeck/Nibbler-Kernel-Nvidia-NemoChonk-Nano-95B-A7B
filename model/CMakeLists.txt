# The tensor index of the checkpoint's safetensors files. Needs the standard library, Win32 and nib_json only.
add_library(nano5_model STATIC safetensors.cpp model.h)
target_link_libraries(nano5_model PUBLIC nib_json)
