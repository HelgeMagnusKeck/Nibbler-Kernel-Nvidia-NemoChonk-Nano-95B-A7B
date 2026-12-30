# media_tests: the sizes and grids of pictures. No GPU, no model files.
add_executable(nano5_media_tests media_tests.cpp)
target_link_libraries(nano5_media_tests PRIVATE nano5_media)
