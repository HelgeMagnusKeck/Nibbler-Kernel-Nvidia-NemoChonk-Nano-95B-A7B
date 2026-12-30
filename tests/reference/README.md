# The reference programs

The model once more in Python, slow and plain, written from the description of the model and not from the engine's code.
They make the stored values the tests compare the engine with. No test runs them.

They need Python 3 with numpy, and `regex` for the tokenizer; `pixtral_ref.py` needs torch, safetensors, Pillow and
mistral_common. They read the model's folder from `NANO5_MODEL_DIR`. Run them with `-I`, from the top of the repository.

| Program | Command | Makes |
| --- | --- | --- |
| `tekken_ref.py` | `--tests tests/reference/tekken_tests.json` | texts with their token ids; `--check <n>` compares its own two ways to split a text |
| `chat_ref.py` | `--examples tests/reference/chat_examples.json` | requests with their prompts, and replies with what is in them |
| `../chat/gen_cases.py` | | `tests/chat/cases.json`: 400 random requests and 3,000 random replies |
| `../text/make_golden.py` | | `tests/text/golden.bin`: token ids of texts in many scripts |
| `model.py` | `--chat "<text>" --gen <n>` | nothing: the likeliest next tokens, for a look at the model itself |
| `golden.py` | | a folder with every layer's output for one short prompt, for the test `golden`; `--out` or `NANO5_GOLDEN_OUT` names where |
| `pixtral_ref.py` | `<model folder> <picture> <prefix>`, `REF_SAVE=<file>` | `tests/vision/data/pixtral_shapes.ref.bf16`, the image encoder's rows for the picture beside it |
