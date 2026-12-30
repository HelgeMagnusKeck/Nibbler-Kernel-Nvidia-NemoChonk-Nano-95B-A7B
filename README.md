<h1><img src="docs/readme/title.svg" width="924" height="56" alt="Nibbler Kernel, Mistral 5 Nano. CUDA engine for the Nibbler server · RTX Spark and DGX Spark · mistralai/NemoChonk-Nano-95B-A7B"></h1>

**Kernel for the [Nibbler Server](https://github.com/HelgeMagnusKeck/Nibbler).** Runs Mistral 5 Nano 95B A7B on NVIDIA N1X and GB10.

<p align="center">
  <img src="docs/readme/stats.svg" alt="Nibbler for Mistral 5 Nano: Nano 95B-A7B Mistral 5 Nano; RTX Spark N1X laptops, Windows on Arm; DGX Spark GB10, Linux (DGX OS); 64 GB given to the GPU when measured. Speeds: 617 tok/s rewriting a C++ file; 223 tok/s editing a file like an agent; 126 tok/s writing new code, one request; 636 tok/s 32 requests at once, in total; 9,823 tok/s prefill at its peak; 192 tok/s mean speed of 15 writing tests. mistralai/NemoChonk-Nano-95B-A7B: 0.0106 KL vs BF16, nats (same top token 96.4 %); 225K context x 8 slots (225,280 tokens each)" width="100%">
</p>

<div align="center">

<sub>Speeds of the RTX Spark laptop ([BENCHMARKS.md](BENCHMARKS.md)).
Accuracy is that of the options they were measured with, the least exact; context that of the faster options.</sub>

</div>

This kernel lets the Nibbler server (the repository Nibbler) run Mistral-5-Nano-95B-A7B, whose routed experts are
stored in 4 bits (MXFP4), with the draft layer and the image encoder that come with the model, on the GPU of the RTX
Spark (N1X) and of the DGX Spark (GB10): compute capability 12.1, 48 SMs, memory shared with the processor.

## Features

**Fast**

- **Drafts, chosen every round.** The model's own draft layer guesses the next one to three tokens. Where a reply repeats
  the prompt, up to 32 are copied from there, and up to 128 while a long copy holds. The model checks every one of them.
- **Prompts at up to 9,800 tokens per second,** in number formats made for reading.
- **Up to 32 requests at once.** They share each reading of the weights.
- **A cache for conversations.** An agent sends its whole conversation with every request; only what is new is read. On
  request the conversations are kept on the disk and outlive the server.

**Made for coding agents**

- **Long conversations.** With the faster options, 8 requests at once and 64 GB given to the GPU, each has room for 225,000
  tokens. A single prompt of 910,000 tokens was read in our tests.
- **Thinking levels** low, high and max. The model opens its thinking by itself, or answers at once, whatever the level.
- **Tool calls,** and replies held to a JSON schema by a grammar.
- **The client's `prediction`** is a source of drafts too, for edits of a text the client already has.
- **Pictures.** A picture takes one token for every 28 x 28 pixels and one for each row; a larger one is brought to 1,540
  pixels on its longer side. Videos are refused.

The server adds the rest: the OpenAI and Anthropic APIs, the dashboard and the installer.

## Speed

Tokens per second on a laptop with the RTX Spark and 64 GB given to the GPU, with the fastest options.

```
Reading a prompt     (█ = 200 tok/s)
  8K tokens    ████████████████████████████████████████████████ 9,653
  128K tokens  ███████████████████████████████████████████ 8,565
  1M tokens    ███████████████████████████████ 6,134

Writing, one request     (█ = 10 tok/s; ▒ = spread over C++ / C# / JS)
  New code                ████████████▒ 119-126
  Editing a file          ████████████████▒▒▒▒▒▒ 162-223
  Rewriting a whole file  ████████████████████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 284-617
  Prose, mean of 6 tests  ████████████████ 165

Several requests at once, all together     (█ = 10 tok/s)
  8 requests   ██████████████████████████████████████ 384
  32 requests  ████████████████████████████████████████████████████████████████ 636
```

- **Files are rewritten so fast** because most of the reply is copied from the prompt.
- **The first token** of a short prompt comes after 80 ms, of the next turn in a conversation after 69 ms.
- **Without options the model runs as it is stored, which is slow.** [docs/options.md](docs/options.md#two-sets-for-daily-use)
  has two sets of options for daily use. The speeds here are those of the second, which needs the side file, with a few
  more options.

[BENCHMARKS.md](BENCHMARKS.md) has every test and the settings. We have no measurements of our own from a DGX Spark.

## Quality

The speed does not come from a smaller model. The routed experts, the largest part of it, are used in the 4 bits they were
published in. The other layers were published in 16 bits; the options decide whether they run in 16, 8 or 4.

How far is the result from the model as it was published? The mean KL divergence says how much the probabilities of the
next token differ, here over 1,473 positions of prose, code and thinking:

```
Distance from the published model, lower is closer     (█ = 0.0005)
  First set for daily use, 8 bits              █████ 0.0024
  The 8-bit formats the model was trained for  ██████████ 0.0051
  Fastest options, 4 bits, as in Speed         █████████████████████ 0.0106
```

- **The most likely next token is the published model's** at 98.0 % of the positions with the first set and at 96.4 % with
  the fastest options.
- **Code is closest.** With the fastest options the distance is 0.0044 in code, 0.0095 in thinking and 0.0257 in prose.
- **The 4-bit values of the side file are calibrated:** they were chosen with knowledge of what the layers compute, so that
  neighbours make good for each other's errors. That more than halves the distance against simple rounding.
- **You choose.** The first set is slower and more than four times as close; without any options the model runs in the
  formats it was published in.
- **Drafts do not change what the model writes.** Without a temperature the reply is the same as without them, with one
  it is drawn from the same probabilities.
- **Options marked `[changes replies]`** in `--help` give up some of this for speed or memory.

## Build

The kernel is built in a work tree of the server, which fetches it into `kernels/nano5`:

```
python tools/get_kernels.py nano5
build.cmd main kernels=nano5            Windows on Arm: MSVC, CUDA 13.5
./build.sh main kernels=nano5           Linux on Arm: GCC 14, CUDA 13.0
```

The result is one file, `build/main/bin/kernels/nano5/kernel.dll` or `kernel.so`. `python tools/package.py
build/main/bin --kernel nano5` makes the archive of a release from it. The server's `docs/kernels.md` has the whole way.

People need none of this: the server's installer and the Nibbler app offer the kernel and download it with the model.

## Model files

| What | Where | From |
| --- | --- | --- |
| the model, 63 GB | the folder given with `--model`: `params.json`, `tekken.json`, `consolidated-*.safetensors` and their index | `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Hugging Face |
| the side file, 1.9 GB: most of the layers' matrices in 4 bits, calibrated. Only for `--trunk4` | anywhere, named with `--trunk4-file` | `HelgeKeck/Mistral-5-Nano-95B-A7B-Nibbler`, `trunk-nvfp4.safetensors` |

The files are used where they are. The weights take 46.8 GiB of the GPU's memory with the faster options below, the
conversations what is left of it. `nibbler --model <folder> <options> --plan` says what a start would take on this
computer; `nibbler --help` lists the options.

## Read on

| Document | Tells |
| --- | --- |
| [docs/memory.md](docs/memory.md) | what lies where, how a start decides, what to do when it does not fit |
| [docs/options.md](docs/options.md) | every option, with advice, and two sets for daily use |

## The folders

| Folder | Holds |
| --- | --- |
| `kernel/` | what the server sees: the descriptor, the options, the front and the engine behind the server's interface |
| `text/`, `chat/` | the tokenizer; the chat format, the reader of replies, the mending of broken tool calls |
| `model/`, `load/` | the safetensors files; reading the weights from the disk into their places |
| `kern/` | CUDA kernels: `gdp` the recurrent layers, `dsa` the sparse attention, `prod` the products of the dense matrices |
| `nano/` | the engine: weights and formats, the routed experts, the forward pass, rounds, drafts, the conversation cache, several requests at once |
| `media/`, `vision/` | the size and patches of pictures; the image encoder |
| `names.h` | the server's SDK under this kernel's own names |
| `tests/` | the tests and their stored references; `python tests/run.py` |
| `docs/` | the documents above |

MIT license.
