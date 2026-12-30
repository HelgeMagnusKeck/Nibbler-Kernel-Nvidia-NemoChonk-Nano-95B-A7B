# The chat format: a chat request to the prompt's token ids, segment by segment, and the reader of the model's reply
# (thinking, answer and tool calls, token by token). CPU only.
add_library(nano5_chat STATIC encoder.cpp mend.cpp parser.cpp media.cpp chat.h media.h mend.h parser.h pytext.h hash.h)
target_link_libraries(nano5_chat PUBLIC nib_json nano5_text)
