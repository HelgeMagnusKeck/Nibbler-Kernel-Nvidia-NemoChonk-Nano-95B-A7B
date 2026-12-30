# Benchmarks

The full numbers behind the [README](README.md), measured on one machine: the Surface Laptop Ultra with the NVIDIA RTX
Spark N1X (48 SMs, 128 GB, 64 GB of it given to the GPU), Windows 11 on Arm. The model is Mistral 5 Nano (95B A7B) with
its experts in MXFP4. All speeds are tokens per second.

**On this page:** [The tests](#the-tests) · [What was measured](#what-was-measured) ·
[Writing code](#writing-code) · [Writing prose](#writing-prose) · [Files with line numbers](#files-with-line-numbers) ·
[Prefill](#prefill) · [Time to first token](#time-to-first-token) · [Agent turns](#agent-turns) ·
[Several requests at once](#several-requests-at-once) · [In short](#in-short)

## The tests

The page follows the sections of the Nibbler app's benchmark (its *Benchmark* page).

- **Writing code:** new code, rewriting a whole file, an agent's edit, writing tests for code it was given, and thinking
  before coding, each in C++, C# and JavaScript (15 tests).
- **Writing prose:** a story, an essay, an explanation and a letter, a passage rewritten, and a passage translated into
  German (6 tests).
- **Files with line numbers:** a whole file rewritten and an edit of two functions, with the file shown with line numbers
  in four styles and without.
- **Prefill:** a prompt of source code at ten lengths up to 1M tokens, then an answer of one word.
- **Time to first token:** a short prompt, the next turn of a conversation in the cache, a long prompt, and four prompts
  sent at once.
- **Agent turns:** a coding agent's session of five requests with tools.
- **Several requests at once:** the same C# task sent 1 to 32 times at the same moment.

Temperature 1.0 with fixed seeds; requests sent at the same moment have a seed each. The prompt cache is off except for
the cached next turn and the agent's session. The speeds are the server's own timings.

## What was measured

This kernel in the Nibbler server, with the Nibbler app's benchmark.

- **The settings:** the second [set for daily use](docs/options.md#two-sets-for-daily-use) with `kv-pool`, `router8`, `prompt-gdpc`,
  `prompt-dsa8`, `mtp-sample` and `mtp` 1.
- **Slots:** writing, files with line numbers and the agent's session with 8 slots and a `context` of 131072; prefill,
  time to first token and several requests at once with 32 slots and 1048576.
- **With 32 slots copies are narrower:** a step has room for 288 rows, so a copy window has 8 rows instead of 32, and a
  file is rewritten at up to 308 instead of 617.
- **Noise:** the replies differ from run to run, and with them the speeds. Between two sessions the same test differs by
  up to 10 %. A warm computer is slower: long reads one after the other lose 7 to 23 % while it heats up. So a difference
  of a few percent says nothing.
- There are no measurements of ours from a DGX Spark.

## Writing code

```
Writing code, the 15 tests     (█ = 10 tok/s)
  C++ new code          ████████████ 119   68 % drafts
  C# new code           █████████████ 126   68 % drafts
  JS new code           ████████████ 123   70 % drafts
  C++ rewrite file      ██████████████████████████████████████████████████████████████ 617   89 % drafts
  C# rewrite file       ████████████████████████████ 284   60 % drafts
  JS rewrite file       ████████████████████████████████ 320   50 % drafts
  C++ code edit         ████████████████ 162   46 % drafts
  C# code edit          ██████████████████████ 223   52 % drafts
  JS code edit          ████████████████ 164   54 % drafts
  C++ write tests       ████████████ 117   58 % drafts
  C# write tests        █████████████ 127   54 % drafts
  JS write tests        █████████████ 130   53 % drafts
  C++ think, then code  █████████████ 125   56 % drafts
  C# think, then code   ████████████ 125   66 % drafts
  JS think, then code   ████████████ 121   62 % drafts
```

- **Mean of the 15 speeds: 192.** Fastest test: rewriting a C++ file, **617**. All tokens over their writing time: 139.
- **"Drafts"** is the share of the drafted tokens that was kept.
- **The mean is lifted by the copies:** rewriting and editing take long pieces from the prompt.

## Writing prose

```
Writing prose, the 6 tests     (█ = 10 tok/s)
  Short story    ██████████ 100   52 % drafts
  Essay          █████████████████ 167   63 % drafts
  Explain        █████████████ 133   72 % drafts
  Letter         █████████████ 131   38 % drafts
  Rewrite prose  ███████████████████████████████ 313   58 % drafts
  Translate      ███████████████ 148   44 % drafts
```

- **Mean of the 6 speeds: 165.**
- **Free prose runs at 100-167.** The rewrite copies most of the passage and runs at 313.

## Files with line numbers

```
Files with line numbers, four styles and none     (█ = 10 tok/s; ▒ = spread over the styles)
  Rewrite the whole file  █████████████████████████████████████████▒▒▒▒▒ 410-459
  Edit two functions      ███████████████▒ 148-160
```

- **A file with line numbers** is copied about as fast as one without: 410 to 441 against 459.
- **Edits of two functions gain nothing from wide copies:** the copied pieces are short, and only 26 to 37 % of
  the drafts were kept.

## Prefill

Prefill is reading the prompt before the first token is written. The ten lengths were read right after each other.

```
Prefill: reading a prompt of source code     (█ = 200 tok/s)
  4K tokens    ██████████████████████████████████████████ 8,457
  8K tokens    ████████████████████████████████████████████████ 9,653
  16K tokens   ███████████████████████████████████████████████ 9,350
  32K tokens   ███████████████████████████████████████████████ 9,417
  64K tokens   ███████████████████████████████████████████████ 9,322
  128K tokens  ███████████████████████████████████████████ 8,565
  192K tokens  ████████████████████████████████████████ 8,085
  256K tokens  ██████████████████████████████████████ 7,560
  512K tokens  ███████████████████████████████████ 6,942
  1M tokens    ███████████████████████████████ 6,134
```

- **Mean of the 10 reads: 8,349.** Up to 256K it is 8,801.
- **Fastest within a read: 9,823.** The fastest whole read is 9,653, at 8K.
- **A prompt of 910,557 tokens** is read in 149 s.
- **Long prompts are slower** because attention has more to choose from, and because the chip gets less power as it warms
  up.

## Time to first token

| Test | New prompt tokens | First token |
| --- | ---: | ---: |
| Short prompt, cold | 34 | **80 ms** |
| Next turn, about 14,300 tokens in the cache | 31 | **69 ms** |
| Long prompt, cold | 28,516 | **3,096 ms** |
| Four prompts at once, about 1K, 4K, 8K and 16K tokens | | **1,032 ms** (median) |

## Agent turns

- **The whole session of five requests took 6.0 s.** The replies are sampled and differ in length, and the time with them.
- **The first token of a later step** came after 183 ms on average.

## Several requests at once

```
Requests sent at the same moment, all tokens together     (█ = 10 tok/s)
  1 at once   ████████████ 124
  2 at once   ███████████████████ 189
  4 at once   ████████████████████████████ 280
  8 at once   ██████████████████████████████████████ 384
  16 at once  █████████████████████████████████████████████████ 491
  32 at once  ████████████████████████████████████████████████████████████████ 636
```

- **All requests together: 636 with 32 at once,** 384 with 8.

## In short

- **Reading:** 8,500 to 9,700 tokens a second up to 128K, 6,134 at 1M.
- **Writing:** new code at 119 to 126, a file rewritten at up to 617, 192 on average over the 15 tests; prose 165.
- **Several requests:** 384 tokens a second with 8 at once, 636 with 32.
- **First token:** 80 ms for a short prompt, 69 ms for the next turn of a cached conversation.
