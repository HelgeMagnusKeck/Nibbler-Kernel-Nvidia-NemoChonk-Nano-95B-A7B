# What a load is planned in, and the unbuffered reads from the disk. The load itself is in nano/weights.cpp.
if(WIN32)
    set(nano5_load_reader reader.cpp)
else()
    set(nano5_load_reader reader_linux.cpp)
endif()
add_library(nano5_load STATIC ${nano5_load_reader} reader.h loader.h convert.h fragment.h)
target_link_libraries(nano5_load PUBLIC nib_nvidia nano5_model)
