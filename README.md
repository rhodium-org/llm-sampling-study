# llm-sampling-study

Can random sampling replace part of the arithmetic of a language model, and is it faster? This repository holds the experiments and
their results. What worked is in the engine: [rhodium-org/llama.cpp](https://github.com/rhodium-org/llama.cpp), branch
`output-elimination`.

**Short answer:** not for the weights, but yes for the past. In a long chat a model spends most of its time looking back at
earlier tokens. Reading a quarter of them, in random blocks guided by where it looked before, saves more the longer the chat is.
The replies keep their facts, but about 8 in 100 more of them say something else than rounding alone would make them say. Reading
a long prompt can be made linear in its length in a similar way, at about twice that cost.

Everything here can be repeated from this repository, public models (Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct and
Qwen2.5-7B-Instruct-1M) and the documentation of llama.cpp. Processor times are from a laptop (Intel i5-8265U, 4 threads) and,
where it says so, from a desktop computer (AMD Ryzen 7 PRO 4750G, 8 threads), card times from an RTX 2060 and an RX 5700 XT. Other
machines will differ.

## What was found

| Idea | Result | Finding |
|---|---|---|
| Guided random blocks: read a quarter of the past | As many facts as with other rounding, up to 120000 tokens, but 8 in 100 more replies change their meaning; tokens 2 times faster after 7000 tokens and 6 times after 30000 on a laptop, 8 times on a desktop processor, 1.2 to 1.6 times after 30000 on a graphics card | FND-0021, FND-0022, FND-0024, FND-0041, FND-0043, FND-0045 |
| Read a long prompt with its start, the newest tokens, the places where its rare words were mentioned before, and random blocks from every doubling of the distance | 120000 tokens in 53 seconds instead of 149 on a graphics card, 30000 in 11 minutes instead of 21 on a laptop; as many facts as after normal reading, but 15 in 100 more replies change their meaning | FND-0034, FND-0037, FND-0038, FND-0040, FND-0043, FND-0045 |
| Let the newest words of a chat lead its reply, too | They lead to 95% of what an answer needs, but the replies do not get better | FND-0036, FND-0039 |
| Read a long prompt with random blocks only, each counting in full | No facts lost up to 30000 tokens, many at 120000 | FND-0030, FND-0032, FND-0037 |
| Averages of far blocks, a fixed butterfly | Little or no gain on a finished model | FND-0028, FND-0029 |
| Read keys and values once for the heads that share them | No loss at all, 1.4 to 3 times faster on the processor | FND-0009 |
| Sample the values of past tokens, score all keys | Good replies, less time on the processor, nothing on a card | FND-0006, FND-0007, FND-0008 |
| Compute exact logits only for the likely next tokens | 32 of 32 replies keep their meaning | FND-0001 |
| Coarse weights plus corrections | Beat plain rounding at equal bits, gain little time | FND-0003 |
| Skip neurons of the feed-forward layers | Costs as much meaning as strong rounding | FND-0002 |
| Sample the terms of a matrix product | Clearly worse than keeping the largest | FND-0018 |
| Stochastic search for the next token, for the important past tokens | Fails; reads too much memory | FND-0017, FND-0010 |
| Trees of merged neurons, layers that vote early, copying text | Not better than the simple rivals | FND-0004, FND-0005 |

Attention is the exception because its weights are positive and add up to one: nothing cancels, so a sampled sum stays close
(FND-0006). It also moves slowly from one new token to the next, which tells where to read (FND-0010).

## Do the replies survive?

26 chats of 2700 to 30000 tokens, complete replies, read blind. The readers are language models, and they did not know which version was
which. The first two are both Claude Opus 5.6, the model that also wrote the code; they agree on the meaning of 152 of 156 replies, which
shows a steady judge and not two opinions. Claude Sonnet 5.6 then read the same sheets: it agrees with the first reader on 138 of 156 and
comes to the same conclusions (last two columns, `readers_tally.txt`). The yardstick is the exact attention with another number of threads: it changes nothing but the
rounding, and still changes the wording of most replies.

| Attention | 16 chats, facts of 57 | Quality 0-2 | 4 longest chats, facts of 18 | Quality | 6 questions on a whole document, points of 31 | Quality | Sonnet: all points of 106 | Sonnet: quality, whole document |
|---|---|---|---|---|---|---|---|---|
| exact, other rounding | 51 | 1.38 | 15 | 1.12 | 22 | 1.33 | 87 | 1.17 |
| guided blocks, 25% | 52 | 1.50 | 15 | 1.00 | 25.5 | 1.33 | 92 | 1.33 |
| guided blocks, 12.5% | 50 | 1.44 | 14 | 0.62 | 22 | 0.58 | 86 | 0.50 |
| 0.1% cut, sampled | 51 | 1.44 | 15 | 0.88 | 23 | 1.50 | 88 | 1.17 |

Of the 26 replies with other rounding 12 say the same as the normal one, 12 differ in some content, 2 are broken; with a quarter read 12, 11 and 3, with
an eighth 10.5, 12 and 3.5, with the cut 14, 11 and 1. What the readers were told, and what these steps mean, is in `readers.md`.

With a quarter read no loss was found in these 26 chats; with an eighth, answers got worse when the question needs the whole text. Both models say so. Intervals:
`judgeblocks_tally.txt`, `readers_tally.txt`. There are only four chats near the model's limit of 32768 tokens, and one small model.

## How fast?

Milliseconds for one token of a reply, everything included, two rounds. 60000 and 120000 are for speed only: the same chat was put into the
memory two and four times. These times are for replies; reading a prompt is the next
section.

Laptop. "Main project" is our build with the shared reads switched off (`GGML_CPU_FA_GQA=0`), which is how llama.cpp itself computes; the shared
reads and "Blocks, all" are exact:

| Memory | Tokens before | Main project | Shared reads | Blocks, all | Blocks, 25% | Blocks, 12.5% | 0.1% cut, sampled |
|---|---|---|---|---|---|---|---|
| F16 | 5126 | 101 | 70 | 65-66 | 54 | 52-60 | 67-68 |
| F16 | 6833 | 116-117 | 75-76 | 71-73 | 56-57 | 52-54 | 74 |
| F16 | 29983 | 463-467 | 172-176 | 156 | 76-77 | - | - |
| F16 | 59966 | 931-938 | 290-296 | 270-281 | 110-111 | - | - |
| F16 | 119932 | 1865-1869 | 588-637 | 496-498 | 169-171 | - | - |
| Q8_0 | 5126 | 97-98 | 78 | 67 | 54-56 | 52-61 | 63-64 |
| Q8_0 | 6833 | 114-115 | 88 | 73-74 | 57 | 53-54 | 69-70 |
| Q8_0 | 29983 | 355-361 | 224-225 | 151-153 | 78-79 | - | - |
| Q8_0 | 59966 | 669-686 | 427-440 | 258-265 | 109-111 | - | - |
| Q8_0 | 119932 | 1302-1374 | 769-782 | 487-498 | 168-185 | - | - |

A desktop processor, AMD Ryzen 7 PRO 4750G, 8 threads, two rounds on a computer that also does other work (`time_processor.sh`, `long/replies.txt`):

| Memory | Tokens before | Main project | Shared reads | Blocks, all | Blocks, 25% |
|---|---|---|---|---|---|
| F16 | 6833 | 72-95 | 64-87 | 71-80 | 58-69 |
| F16 | 29983 | 685-703 | 149-156 | 136-151 | 80-88 |
| F16 | 59966 | 1363-1369 | 257-265 | 268-276 | 105-115 |
| F16 | 119932 | 2649-2820 | 457-474 | 452-492 | 157-161 |

RTX 2060 with the whole model on the card:

| Memory | Tokens before | Normal | Blocks, 25% | Blocks, 12.5% |
|---|---|---|---|---|
| F16 | 6000 | 6.0-6.1 | 5.7 (1.06x) | 5.5-5.6 (1.09x) |
| F16 | 30000 | 8.3-8.5 | 7.3-7.4 (1.15x) | 6.8 (1.23x) |
| F16 | 60000 | 11.3-11.4 | 8.5 (1.34x) | 7.6-7.7 (1.49x) |
| F16 | 120000 | 17.2 | 11.1-11.4 (1.53x) | 9.1 (1.88x) |
| Q8_0 | 6000 | 7.1-7.2 | 6.1-6.2 (1.16x) | 5.9-6.0 (1.21x) |
| Q8_0 | 30000 | 14.1-14.2 | 8.6-8.7 (1.63x) | 7.4 (1.91x) |
| Q8_0 | 60000 | 22.7-22.9 | 11.3 (2.02x) | 9.0 (2.54x) |
| Q8_0 | 120000 | 40.3-40.5 | 16.7 (2.42x) | 11.9-12.0 (3.38x) |

A token after an empty chat takes about 50 ms on the laptop and 5 ms on the card, so short chats gain little.

## Reading a long text

Normal reading costs the square of the length, 70% of it for looking back at 30000 tokens. With `--read-far N` every token sees a fixed amount of
the past: the first 256 tokens, the newest 1024, and N from in between. Half of these are the blocks that hold the rarest words of what is being
read, so that a name which comes up again leads back to what was said about it. The others are random, the same number from every doubling of the
distance, and count one over their probability, 16 times at most.

From beginning to end, 1.5B model (`long/replies.txt`, `reading/time_reading.txt`, `reading/time_reading_words.txt`). "Normal" is exact, with shared
reads on a processor. On the laptop other programs used up to half a processor during the runs with far tokens, which once more took 9.0 minutes with the
first version of the rule after 9.3 on the day before:

| | Tokens | Normal | 4096 far tokens | 1024 far tokens |
|---|---|---|---|---|
| RTX 2060 | 30000 | 13.1 s | 11.9 s (1.1x) | 9.4 s (1.4x) |
| RTX 2060 | 60000 | 41-42 s | 25 s (1.6x) | 19 s (2.2x) |
| RTX 2060 | 120000 | 149 s | 53 s (2.8x) | 38 s (3.9x) |
| Ryzen 7 PRO 4750G | 29982 | 5.5-5.6 min, main project 7.4-7.5 min | 3.6-3.7 min | 2.8-2.9 min |
| Laptop | 29982 | 17.5 min, main project 21.0 min | 11.1 min | 8.8 min |

## Do the replies to long texts survive?

Complete replies, read blind by two different models, Claude Opus 5.6 and Claude Sonnet 5.6, who agree on 410 of 420 counts of facts. Points, and how
many replies keep the meaning of the normal one (`long/both_tally.txt`, `long/all_tally.txt`). None of the long texts shaped the rules, and the bar was
written down before anybody read a reply: nine tenths of the points that other rounding gets (REQ-0024, REQ-0025).

| Read / answered | 16 chats of 12000 to 30000 tokens, 1.5B model | Six texts of 60000 tokens, 7B model | Six texts of 120000 tokens, 7B model |
|---|---|---|---|
| everything / normal, other rounding | 49 of 64, 12 of 16 | 106 of 120, 20 of 30 | 102 of 121, 14 of 30 |
| 4096 far tokens / normal | 50, 10.5 | 103, 11 | 108, 12 |
| everything / 25% guided blocks | 46, 10.5 | 106, 17 | 98.5, 14 |
| 4096 far tokens / 25% guided blocks | 50, 9 | 101.5, 12.5 | 99, 10.5 |

The replies keep the facts. Whether they also say the same as the normal reply is a stricter question, and there something is lost. Over the twelve
long texts 57% of the replies keep the meaning with other rounding, 52% with guided blocks (p 0.19) and 38% after reading with 4096 far tokens, alone
and together with guided blocks (18 points fewer, 95% interval 5 to 32, p 0.014; together 4 to 33, p 0.016). Most of the others differ in some content
and still answer in the same way. Broken, or saying something substantially different, are 0.5 of 60 replies with other rounding, 0.5 with far tokens,
1 with guided blocks and 3.5 with both (FND-0044, `long/all_tally.txt`; the scale and the instructions of the readers: `readers.md`).

The loss with guided blocks could be chance in these texts alone. Over all replies that were judged, here and in a second engine,
[ferrous-llm](https://github.com/rhodium-org/llm-sampling-study/tree/ferrous-v1/engines/ferrous-llm), it probably is not (FND-0045,
`long/engines_tally.txt`):

| | Replies judged | Same meaning as the normal reply | with other rounding | Fewer in 100 (95% interval) | p |
|---|---|---|---|---|---|
| 25% guided blocks | 144 | 77.5 | 88.5 | 8 (1 to 14) | 0.036 |
| 4096 far tokens | 92 | 45.5 | 59.5 | 15 (6 to 24) | 0.007 |
| both | 92 | 42.5 | 59.5 | 18 (10 to 28) | 0.001 |

Both methods together are weaker at one kind of question, to collect four statements about one thing from all over a long text: 34 of 48 points, each
alone 39 and 40, other rounding 40. Letting the newest words of a chat lead its reply to such places was tried: they find them, but the replies do not
get better (FND-0039).

With fewer far tokens more is lost (`long/t30_tally.txt`, `long/unseen_tally.txt`, always answered with the normal attention):

| How the text was read | 16 chats of 12000 to 30000 tokens | Three texts of 60000 | Three texts of 120000 |
|---|---|---|---|
| everything, other rounding | 49 of 64, 12.5 of 16 | 54 of 60, 11.5 of 15 | 49.5 of 61, 5 of 15 |
| 4096 far tokens | 50, 11 | 51, 6.5 | 53.5, 5 |
| 1024 far tokens | 45, 5.5 | 48, 6.5 | 47, 6 |
| first version: 1024, all at random, each counting in full | 49, 8.5 | 47, 5.5 | 42.5, 2.5 |

## Files

| Where | What |
|---|---|
| `idd/` | The study as a [throughline](https://github.com/rhodium-org/throughline) graph: questions (REQ), how each was checked (TEST), what came out (FND), sources (SRC) |
| `run_part1.sh`, `part1.txt`, `rc_report.txt` | Sampling the weights and choosing the output token |
| `run_elim.sh`, `ffn/`, `judge*/` | Output elimination, coarse weights, blind readings of short replies |
| `track/`, `blocks/`, `shared/` | Where attention goes, reading in blocks, shared reads: each with its own README |
| `run_replies.sh`, `replies/`, `judgeblocks/` | The long chats: replies, reading sheets, scores |
| `readers.md`, `test_readers.py` | What the readers were told, word for word, and a check that no file of scores is missing |
| `tally_engines.py`, `long/engines_tally.txt` | How often the meaning survives, over all scores of two engines |
| `tallyreaders.py`, `readers_tally.txt` | Two different models as readers of the same sheets |
| `long/`, `mklong120.py`, `long120.json`, `gpu/long_texts.sh` | Texts of 60000 and 120000 tokens with a 7B model: replies, sheets, scores |
| `mkjudge120.py`, `tally120.py`, `mkjudge30.py`, `tally30.py` | Their sheets and scores, and the decisions that were written down before |
| `blocks/words.py`, `server_read_check.py`, `time_processor.sh` | Where the newest words of a chat lead, reading in the real server, times on a computer without a card |
| `time_blocks.sh`, `attn/` | Whole tokens on the processor |
| `reading/`, `mkhidden.py`, `time_reading.sh` | Reading long texts: recorder, study of the rules, replies, scores, times |
| `gpu/` | The kernels tried on graphics cards, and the timing on them |

## Run

```sh
git clone -b output-elimination https://github.com/rhodium-org/llama.cpp ../llama.cpp   # or LLAMA_CPP=path
python -m venv .venv && .venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The models go into `model/` (Qwen2.5-0.5B-Instruct) and `model-15/` (1.5B), as downloaded from Hugging Face. The long chats use the 1.5B model
with 4-bit feed-forward weights and the rest at 8 bits:

```sh
python ../llama.cpp/convert_hf_to_gguf.py model-15 --outtype f16 --outfile m15-f16.gguf
../llama.cpp/build/bin/llama-quantize --tensor-type "ffn_(up|gate|down)=q4_k" m15-f16.gguf m15-ffn-q4_k.gguf Q8_0
```

The `run_*` and `time_*` scripts say at their top what they do and most of them how long they take.

## Origin

The search methods come from stochastic search (H. J. Grech-Cini, *Locating Facial Features*, PhD thesis, University of Reading, 1995).
Code and text here were written by an AI (Claude); the graph marks every item so, and nothing in it has been ratified yet.
Related work that the study builds on or is compared with is listed as SRC items, among them Quest (guided pages, 2024) and the shared-read
kernel by xerootg for llama.cpp. MIT licence.
