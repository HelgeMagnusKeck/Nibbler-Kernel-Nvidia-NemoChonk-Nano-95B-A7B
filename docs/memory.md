# Memory

What lies where, how a start decides, and what to change if it does not fit. GiB is 2^30 bytes, GB is 10^9.

`nibbler --model <folder> <options> --plan` gives the figures for your computer and your options. It reads only the
headers of the files and does not touch the GPU. A start takes the same decisions with the same code (`fit_start` in
`nano/engine.cpp`, `nano/ctx_fit.h`).

## Where everything lies

With the second of the [two sets for daily use](options.md#two-sets-for-daily-use):

| What | Size | Where |
| --- | ---: | --- |
| the experts of the layers | 42.8 GiB | GPU |
| all other weights, with the draft layer and its experts | 4.0 GiB | GPU |
| rows of the conversations | what is left | GPU |
| snapshots, 28.4 MB each | 0.6 GiB for 8 slots with 3 each | GPU |
| the running state of each slot: `mtp + 1` times 28.4 MB | 0.4 GiB for 8 slots with `mtp` 1 | GPU |
| room for a chunk | 213 KB per row, 1.6 GiB for 8,192 | GPU |
| image encoder at work | 0.8 GiB | GPU |
| the embedding | 1.5 GiB | pinned RAM |
| the output matrix in 8 bits, with `head-screen` | 0.8 GiB | pinned RAM |
| the image encoder's weights and its picture cache | 3.3 GiB | pinned RAM |

*Pinned RAM* is ordinary memory that is locked in place so that the GPU can read it. The embedding is there because a
token reads one row of it. So is the exact output matrix, of which a row needs only the lines that pass the first
look. The image encoder's layers are copied to the GPU one after the other while a picture is read.

There is one copy of each weight. Two things are kept in a short form beside it: the draft layer's short vocabulary, and
with `head-screen` the output matrix in 4 bits.

## What a token costs

Each of the 8 attention layers keeps a key, a value and an index key for every token, and with `mtp` the draft layer
does too:

| | Per layer | With the draft layer | Without |
| --- | ---: | ---: | ---: |
| BF16 | 1,024 + 132 bytes | 10,404 | 9,248 |
| `kv8` | 528 + 132 bytes | 5,940 | 5,280 |

The recurrent layers cost nothing per token. That is why a conversation of 200,000 tokens needs only 1.2 GB with `kv8`.

## What a start does

1. It takes the memory that is free on the GPU, less half a GiB for the driver, the kernels' code and the graphs.
2. It subtracts the weights, with the room the load needs for converting them, the buffers and the snapshots.
3. What is left is for conversations. If it is not enough for `context` tokens in every slot, the context becomes the
   largest multiple of 4,096 that fits, at least 8,192. With `context-strict` the start ends with an error instead,
   which says what would fit.
4. `prompt-chunk` 0 means 8,192 rows if that still leaves the context asked for, or 131,072 tokens if more was asked
   for. Otherwise 4,096. The long chunks take 0.8 GiB more and read prompts of 16,000 to 64,000 tokens 9 to 10 % faster.

The server's settings and this plan decide together whether a second model fits beside this one.

**The GPU's part under Windows.** The chip has one memory. Windows gives a fixed part of it to the GPU, set in the
NVIDIA app (System > Advanced > GPU memory). This model wants 64 GB. If a start fails, its message names the part that
would do.

**The DGX Spark** has no such parts. GPU and programs take from the same memory. A start counts what Linux calls
available, subtracts the pinned memory too, and leaves 4 GiB more alone. If not even 8,192 tokens fit, it refuses,
since Linux would otherwise kill a process in the middle of the load. The 4 GiB are an estimate.

## Slots or length

What a start leaves for conversations on a computer with 64 GB for the GPU, of which 61.95 GiB are free. The options are
the faster set with `mtp 3`, and `context` is 262,144:

| Slots | Each slot has | With `kv-pool`: all together | With `kv-pool`: one request up to |
| ---: | ---: | ---: | ---: |
| 8 | 225,280 | 1,805,000 | 262,144 |
| 16 | 102,400 | 1,521,000 | 262,144 |
| 24 | 57,344 | 1,249,000 | 262,144 |
| 32 | 32,768 | 977,000 | 262,144 |

With `context` 1048576 and `kv-pool` a request may have up to a million tokens, and 8 slots share 1,773,000. A prompt
of 910,557 tokens was read in 149 seconds, with 32 slots.

From 16 slots on the start without `kv-pool` uses chunks of 4,096 rows to save memory. The pool keeps 8,192.

## What the options cost

| Option | GPU | Pinned RAM |
| --- | --- | --- |
| `trunk8`, `trunk4` | half, or a little over a quarter, of the matrices they cover | |
| `head8` | -0.75 GiB | |
| `head-screen` | -0.3 GiB more | +0.8 GiB |
| `moe-sparse` with `expert-s2` | -4.6 GiB | |
| `kv8` | 5,940 instead of 10,404 bytes per token | |
| `mtp` | the draft layer: 1.6 to 1.75 GiB, by its format; 28.4 MB per slot for each draft; 660 or 1,156 bytes per token | |
| `mtp-hot` 32768 | 0.09 GiB with `head8`, else 0.19 | |
| `snapshots` | 28.4 MB per slot and place | |
| `prompt-chunk` | 213 KB per row | |
| `slots` | the state, the snapshots and a few buffers of each | |
| `no-vision` | -0.8 GiB | -3.3 GiB |
| `image-cache-mib` | | what you set |
| `experts-host-gib` | minus what you set | plus what you set |
| `experts-cache-gib` | what you set | |
| `copy-corpus` | | what you set, ordinary RAM |

**The experts' scales.** An expert has a scale for each 16 values. With `moe-sparse` they are stored as steps of 2 bits
above a base per row, which holds exactly the same numbers in 59 KB per expert instead of 393. The few rows whose
scales lie too far apart have a table of their own.

## When it is not enough

In this order, by what it costs you:

1. `kv8`, `moe-sparse`, `trunk8` and `head8` with `head-screen`, if they are off. Most of them make it faster too.
2. `--no-vision`, if you need no pictures.
3. Fewer `slots` or a shorter `context`. Or `kv-pool`: the same memory, but not divided.
4. `--prompt-chunk 4096`: 0.8 GiB, for reading about a tenth slower.
5. `experts-host-gib`: the experts that are chosen least move to ordinary memory. The ranking is part of the kernel
   (`nano/expert_rank.inc`).

| `experts-host-gib` | Choices that fall on an expert in RAM |
| ---: | ---: |
| 4 | 0.2 % |
| 8 | 1.1 % |
| 16 | 7.2 % |
| 24 | 19.4 % |

With 24 GiB moved, writing was 1 % slower and reading 3 %. Text in Chinese, Japanese or Korean chooses other experts
than the ranking expects and pays more. Pinned memory plus 4 GiB must be free, or the start is refused. On the DGX Spark
the option moves memory from one pocket to the other and helps nothing.

`experts-cache-gib` keeps copies of the moved experts that are in use on the GPU. It is meant for a GPU with memory of
its own behind a slow bus. On this chip both memories are the same chips, and a cache only adds work.
