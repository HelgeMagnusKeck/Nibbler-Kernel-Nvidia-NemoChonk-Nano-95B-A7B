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

## What it can do

Chat with the thinking levels low, high and max; tool calls; JSON answers and strict tools, held to their schema by a
grammar; pictures; up to 32 requests at once; a cache that lets conversations go on where they stopped; drafts from the
model's own draft layer, from the text itself and from the client's `prediction`.

The model opens its thinking by itself, or answers at once, whatever the level. A picture is made smaller if its longer
side has more than 1,540 pixels and takes one token for every 28 x 28 pixels and one for each row; videos are refused.

Drafts do not change what the model writes: without a temperature the reply is the same as without them, with one it is
drawn from the same probabilities. The options marked `[changes replies]` in `--help` give exactness up for speed or
memory.

Without options the model runs as it is stored, which is slow. [docs/options.md](docs/options.md#two-sets-for-daily-use)
has two sets of options for daily use, one of them with the side file.

It writes new code at 119 to 126 tokens per second, copies files at up to 617, and reads prompts of up to 128K tokens at
8,500 to 9,700 and one of a million at about 6,100, on an RTX Spark N1X: [BENCHMARKS.md](BENCHMARKS.md).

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
