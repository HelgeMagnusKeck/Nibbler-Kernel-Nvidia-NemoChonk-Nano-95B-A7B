# text_tests: the tokenizer against the reference's ids (golden.bin, written by make_golden.py), round trips, the UTF-8
# stream, hostile input, speed. No GPU; needs the tokenizer.
add_executable(nano5_text_tests text_tests.cpp tekken_goldens.cpp reference_goldens.cpp properties.cpp speed.cpp check.h mini_json.h)
target_link_libraries(nano5_text_tests PRIVATE nano5_text)
target_compile_definitions(nano5_text_tests PRIVATE FP4_REPO_DIR="${NANO5_DIR}")
