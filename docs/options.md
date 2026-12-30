# Options

Every option of this kernel: what it does, what it costs, and when to change it. They are defined in
`kernel/settings.cpp`, and `nibbler --help` lists them too.

On the command line an option is `--prompt-chunk 4096`, a switch `--trunk8` or `--no-vision`. In a settings file it
stands in the model's `options` under the same name or its key: `"promptChunk": 4096`, `"vision": false`. (The server's
docs/settings.md describes the file.)

*Changes replies* means: other text than without the option, a little further from the model. How far is measured as the
mean KL divergence from the model in the format it was published in (its dense layers in BF16), over 1,473 positions of
prose, code and thinking, and as the share of positions where the likeliest token is the same. Two computations of one
and the same model that only add up in another order are 0.0008 apart.

**Without options** the model runs as it is stored: the closest replies, slow, with room for 131,072 tokens in each of 4
slots if the memory allows.

## Two sets for daily use

For a computer with 128 GB, 64 of them for the GPU. The first set:

```
nibbler --model <folder> --context 262144 --slots 8 --trunk8 --head8 --head-screen 16384 --moe-sparse --kv8 ^
  --prompt-a8 2 --prompt-moe4 --mtp 1 --mtp-hot 32768 --copy 32 --copy-wide 128 --snapshots 3 --snap-stride 8192
```

The second set is faster and needs the side file. It is the first and

```
  --trunk4 gdp,dsa,dense,shared,mtp --trunk4-file <file> --prompt-t4x2
```

The context becomes smaller when the memory does not hold it.

## How much at once

| Option | Key | Default | |
| --- | --- | --- | --- |
| `context` | `context` | 131072 | tokens of one conversation, prompt and reply; 2 to 2097152. Every slot takes its memory at the start: 10,404 bytes per token (9,248 without `mtp`), with `kv8` 5,940. What does not fit becomes the largest multiple of 4,096 that does |
| `context-strict` | `contextStrict` | off | such a start ends with an error that says what would fit |
| `slots` | `slots` | 4 | requests that run at the same time, 1 to 32; others wait |
| `kv-pool` | `kvPool` | off | one pool for all slots instead of a share for each: one request can have as many tokens as `context` says while others are short, and more conversations are kept than there are slots. With 16 slots and 262,144 tokens asked for, each gets 102,400 without it and up to all 262,144 with it. The same replies |

## The conversations

A request that goes on from an earlier one reads only what is new.

| Option | Key | Default | |
| --- | --- | --- | --- |
| `cache` | `cache` | on | off: every prompt is read from its beginning |
| `snapshots` | `snapshots` | 2 | places per slot where a conversation can go on, 0 to 8, 28.4 MB each. The recurrent layers cannot go back by themselves: without a snapshot at the right place a prompt is read again |
| `snap-stride` | `snapStride` | 0 | a snapshot every so many tokens of a long prompt too (8192). For several questions on one long text, and for agents that share a beginning |
| `kv8` | `kv8` | off | the attention's keys and values in 8 bits, the form the model was trained with: 1.75 times as many tokens in the same memory. *Changes replies*: KL 0.0012 |
| `kv-disk-gib` | `kvDiskGib` | 0 | disk space for conversations that outlive the server, in the folder of the server's `--store`. Written when the model is unloaded. The files hold their text |
| `cache-trace` | `cacheTrace` | none | a file that says why conversations were read again, with a few words of their text. To find out what a client changes |

## The numbers' formats

These decide the speed of writing: every token reads all dense matrices once.

| Option | Key | Default | |
| --- | --- | --- | --- |
| `trunk8` | `trunk8` | off | the layers' matrices in 8 bits, half the bytes. *Changes replies*: KL 0.0015 with `head8`, 98.4 % the same token |
| `head8` | `head8` | off | the output matrix in 8 bits. *Changes replies*, see `trunk8` |
| `head-screen` | `headScreen` | 0 | with `head8`: a first pass over the vocabulary in 4 bits, then only the tokens that can still win, exactly, in portions of this many (16384). The same tokens; the 8-bit matrix moves to ordinary memory |
| `moe-sparse` | `moeSparse` | off | the experts read only the hidden units that are in use, about 12 %. *Changes replies* by the order of a sum |
| `expert-s2` | `expertS2` | on | with `moe-sparse`: the experts' scales in 2 bits. The same numbers in 4.6 GiB less |
| `trunk4` | `trunk4` | none | matrices in 4 bits: `all`, or some of `gdp`, `dsa`, `dense`, `shared`, `latent`, `mtp`, with commas. Those not named stay as `trunk8` says. *Changes replies*: `gdp,dsa` KL 0.0062; `gdp,dsa,dense,shared` 0.0092, 96.6 % the same token; `latent` on top 0.0139 for hardly any speed. `mtp` changes only the drafts |
| `trunk4-file` | `trunk4File` | none | with `trunk4`: a side file with calibrated values. Without it the values are rounded at the start, and the KL of the largest set is 0.030 instead of 0.014 |
| `trunk4-skip` | `trunk4Skip` | none | with `trunk4`: blocks that stay as they are, such as `0-2,12,38-39` |
| `router8` | `router8` | off | with `trunk8`: the routers that choose the experts in 8 bits. *Changes replies*, by no more than the noise of the measurement; a step is about 0.7 % faster |

## Reading

What is read in another form than a reply is written in *changes replies* a little: the KL of the whole set `trunk8`,
`head8`, `kv8`, `moe-sparse`, `prompt-a8 2` and `prompt-moe4` is 0.0024, 98.0 % the same token; with `trunk4`
`gdp,dsa,dense,shared` and `prompt-t4x2` on top 0.0098, 96.5 %; with `router8`, `prompt-gdpc` and `prompt-dsa8`
besides 0.0106, 96.4 %.

| Option | Key | Default | |
| --- | --- | --- | --- |
| `prompt-chunk` | `promptChunk` | 0 | tokens of a prompt in one pass, to 16384. 0: 8192, or 4096 when the context asked for does not fit otherwise |
| `prompt-budget` | `promptBudget` | 0 | while others write, a prompt is read in pieces of so many tokens between two of their rounds. 0: a whole chunk, a pause of up to 1.9 s for the others. 1024: pauses of 0.3 to 0.7 s, and the new request waits 41 to 59 % longer for its first token |
| `prompt-a8` | `promptA8` | 0 | with `trunk8`: the inputs of those matrices in 8 bits too: 1 with one scale per token, 2 with one per 32 values, which is closer. *Changes replies* |
| `prompt-moe4` | `promptMoe4` | off | the experts' inputs as two 4-bit terms. *Changes replies* |
| `prompt-t4x2` | `promptT4x2` | off | with `trunk4`: the inputs of those matrices as two 4-bit terms. *Changes replies* |
| `prompt-gdpc` | `promptGdpc` | off | the recurrent layers in steps of 16 tokens, for prompts of more than 512. *Changes replies*, by no more than the noise; a conversation that goes on is then close to one that is read anew, not equal to it |
| `prompt-dsa8` | `promptDsa8` | off | with `kv8`: the attention in 8 bits. *Changes replies*; the gain grows with the length of the prompt |

## Writing

Drafts are guesses that a round checks together. They change the speed, never the tokens;
only `mtp-sample` draws other ones.

| Option | Key | Default | |
| --- | --- | --- | --- |
| `mtp` | `mtp` | 0 | tokens the model's own draft layer proposes per round, 0 to 3. One is a good choice; more only with `mtp-auto` |
| `mtp-hot` | `mtpHot` | 0 | with `mtp`: proposals come from this many frequent tokens (32768), not from the whole vocabulary: a proposal takes a quarter of the time. 0.19 GiB, with `head8` 0.09 |
| `mtp-auto` | `mtpAuto` | off | with `mtp 3`: as many proposals per round and request as their own probabilities pay for |
| `mtp-sample` | `mtpSample` | off | with `mtp`, for replies with a temperature: proposals are drawn and tested so that more of them are kept. The reply has the same probabilities, but a seed gives another text |
| `copy` | `copy` | 0 | tokens a round checks while the reply repeats earlier text, 2 to 32. For edits and rewrites of files: with it files were rewritten at 212 to 391 tokens per second where new code came at 87 to 90 |
| `copy-wide` | `copyWide` | 0 | with `copy` of 16 or more: 64 or 128 while a long copy holds. Many slots narrow the copies: with up to 9 a window has 32 rows, with 10 to 18 it has 16, with more 8, and then this never starts. For fast rewrites take 8 slots |
| `copy-corpus` | `copyCorpusMib` | 0 | with `copy`: MiB of RAM for what earlier requests wrote, from which replies may copy; 64 hold about a million tokens. It speeds up retries. Users of one server can tell by the speed whether another has had the same text: only for people who trust each other. Requests with a `cache_salt` stay out |
| `unknown-calls-as-text` | `unknownCallsAsText` | off | what happens when the model calls a function the request does not have. Off: the client gets the call; on: it is text of the answer |

A grammar (JSON answers, strict tools) needs no option. While it holds a reply, the processor chooses the tokens from
whole rows of the vocabulary, and `head-screen` rests; drafts go on. That part of the reply is written about a fifth
slower: a list of 900 tokens at 106 to 113 tokens per second instead of 137 to 143.

## Memory

What a start needs and how it decides is in [memory.md](memory.md).

| Option | Key | Default | |
| --- | --- | --- | --- |
| `experts-host-gib` | `expertsHostGib` | 0 | with `moe-sparse`: so many GiB of the experts that are chosen least are read from ordinary memory. More room for the context, slower reading, and writing a little slower. The start is refused when the RAM cannot spare them and 4 GiB more |
| `experts-cache-gib` | `expertsCacheGib` | 0 | with `experts-host-gib`: GPU memory for copies of those in use. For a GPU with memory of its own; on this chip it is only slower |

## Pictures

| Option | Key | Default | |
| --- | --- | --- | --- |
| `vision` | `vision` | on | off: text only, 0.8 GiB of GPU memory and 3.3 GiB of RAM less, requests with pictures are refused |
| `image-size` | `imageSize` | 1540 | larger pictures are scaled down to this many pixels on the longer side, 28 to 1540. A picture has one token per 28 x 28 pixels and one per row: 3,080 at most |
| `image-cache-mib` | `imageCacheMib` | 256 | RAM for pictures already seen, 6 KiB per token; 16 to 65536 |
