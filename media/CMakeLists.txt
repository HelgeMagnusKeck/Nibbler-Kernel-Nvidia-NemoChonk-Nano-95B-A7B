# From a picture's pixels to the encoder's input: size, resize, patches. CPU only.
add_library(nano5_media STATIC pixtral.cpp media.h)
target_link_libraries(nano5_media PUBLIC nib_api)
