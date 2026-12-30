# The tokenizer: the model's tekken byte-pair encoding (tekken.json's ranks, the pre-split pattern, 1,000 special tokens),
# decoding and a UTF-8 stream for generated tokens. The UTF-8 code and the hash come from the SDK (nib_text); the merging
# is its own, because the model has tokens of up to 1,024 bytes and the SDK's merging takes 255.
add_library(nano5_text STATIC tokenizer.cpp bpe.cpp tokenizer.h split.h unicode_tables.inc)
target_link_libraries(nano5_text PUBLIC nib_text nib_json)
