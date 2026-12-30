# chat_tests: prompts and replies against the worked examples (tests/reference/chat_examples.json) and the generated cases
# (cases.json, written by gen_cases.py), the reader's rules, hostile replies, speed. No GPU; needs the tokenizer.
add_executable(nano5_chat_tests chat_tests.cpp golden.cpp encoder_tests.cpp cases.cpp mend_tests.cpp parser_tests.cpp speed.cpp check.h)
target_link_libraries(nano5_chat_tests PRIVATE nano5_chat)
target_compile_definitions(nano5_chat_tests PRIVATE FP4_REPO_DIR="${NANO5_DIR}")
