# pixtral_check: the image encoder on one picture against the reference's rows (tests/reference/pixtral_ref.py). GPU.
add_executable(nano5_pixtral_check pixtral_check.cpp)
target_link_libraries(nano5_pixtral_check PRIVATE nano5_vision nano5_media)
