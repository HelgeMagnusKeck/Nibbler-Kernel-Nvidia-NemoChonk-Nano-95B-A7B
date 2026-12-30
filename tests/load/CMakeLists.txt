# load_reader: the read queue alone (no GPU unless --pinned): blocks against the mapped file, the end of a file, the ways
# back from unbuffered reads.
add_executable(nano5_load_reader reader.cpp common.h)
target_link_libraries(nano5_load_reader PRIVATE nano5_load)
