# ferrous-llm: what carried over

[ferrous-llm](https://github.com/rohitrppatil9188/ferrous-llm) is an inference engine written from scratch in Rust and CUDA. The fork
[rhodium-org/ferrous-llm](https://github.com/rhodium-org/ferrous-llm) (branch `sampled-attention`, from v0.4.1) got the methods of
[assessment](../../assessment): shared reads, guided blocks for replies, and for reading long texts a random butterfly in which rare words lead half of
the way. This folder has what was measured, how, and by which script. The model is Qwen2.5-1.5B-Instruct (Q4_K_M) with a memory in FP16, unless
something else is said.

## In short

| What | Result |
|---|---|
| Shared reads on a card | A token after 30000 others takes 7.5 ms instead of 193 on an RTX 2060, exact up to rounding. Reading 30000 tokens takes 88 s instead of 272 |
| Guided blocks, a quarter read | 5.6 instead of 7.5 ms after 30000 tokens, 8.4 instead of 15.8 after 120000. As many facts as with other rounding, but after long texts fewer replies say the same as the original's: 9.5 of 16 against 13.5 |
| Without a card, on a laptop | 309 ms with the loops of the original, 197 with shared reads, 109 with a quarter read, after 30000 tokens |
| Far tokens for reading | 4096, half of them by rare words: 74 instead of 88 s for 30000 tokens on the RTX 2060, 299 instead of 679 s for 120000, nothing below about 16000. Up to 30000 tokens as many facts, and 12 of 16 replies say the same as the original's against 13.5 |

Nearly all of the gain on a card is exact. The original engine is fast in short chats and leaves most of the card idle in long ones. Since 2027-01-01
shared reads are on by default in the fork, and `--no-attn-shared` brings back the original. The two methods that approximate need an option.

## Where the time goes

The original gives each of the 12 query heads one group of 128 threads. It walks over the past in four strands, one step after the other, so a longer
chat means more steps, and most of the card waits for memory. Heads that share keys and values read them once each. So the time grows evenly with the
chat, and a faster card does not help: a token after 30000 others takes 192 ms on an RTX 2060 and 191 ms on an RTX 3090. Looking back is 185 of the
192 ms; everything else takes 5 ms, whatever the length.

## Whole tokens on a card

RTX 2060, nothing else on the card, ms for one token of a reply, everything included. The ways took turns, three rounds (two from 60000 on); smallest
and largest of the rounds. (x) = times as fast as shared reads, the best exact method. "Original program" is the engine without our changes, "Original"
the same attention inside the fork. Beyond 32768 tokens the model was not trained, so there only the speed means something.

| Tokens before | Original program | Original | Shared reads | Blocks, all | Blocks, 25% | Blocks, 12.5% |
|---|---|---|---|---|---|---|
| 50 | 4.9 | 5.0-5.1 | 4.8-4.9 | 4.9 (0.99x) | 4.9 (0.99x) | 4.9 (0.99x) |
| 1000 | 10.8-10.9 | 10.9-11.0 | 4.9-5.0 | 5.0 (0.99x) | 5.0 (0.99x) | 5.0 (0.99x) |
| 6000 | 42.0-42.1 | 42.2-42.3 | 5.2-5.3 | 5.4 (0.97x) | 5.0-5.1 (1.04x) | 5.0 (1.05x) |
| 12000 | 79.8 | 80.3 | 5.8-5.9 | 6.0-6.1 (0.96x) | 5.2 (1.13x) | 5.1-5.2 (1.14x) |
| 20000 | 129.9 | 130.5-130.7 | 6.5-6.6 | 6.9-7.0 (0.95x) | 5.4-5.5 (1.20x) | 5.2-5.3 (1.25x) |
| 29982 | 192.3-192.4 | 192.4-193.6 | 7.5-7.7 | 7.9-8.1 (0.95x) | 5.6-5.8 (1.33x) | 5.2-5.5 (1.42x) |
| 60000 | - | 380.1 | 10.3 | - | 6.5 (1.59x) | 5.7 (1.80x) |
| 120000 | - | 755.5-756.1 | 15.8 | - | 8.3-8.4 (1.90x) | 6.7-6.9 (2.37x) |

At 30000 tokens shared reads make a token 26 times as fast, and that is exact up to rounding; sampling adds a factor of 1.3 at 30000, 1.6 at 60000 and
1.9 at 120000 tokens. Choosing the blocks is included. It takes 0.3 ms per token at 30000 tokens and 0.8 ms at 120000 on the processor of that computer,
an AMD Ryzen 7 4750G.

An RTX 3090 needs 3.8 ms with shared reads after 30000 tokens. There guided blocks save nothing below 8000 tokens and 14% at 26000 (3.18 instead of
3.70 ms). That card ran another service, so only quiet moments count and there is no table.

Since shared reads are the default they must not make anybody slower. Short chats, 1.5B model, five rounds in turns, median of the whole token, ms:

| Tokens before | 20 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|
| Original | 4.87 | 4.92 | 5.66 | 6.06 | 7.35 |
| Shared reads | 4.89 | 4.95 | 5.48 | 4.92 | 4.96 |

The attention of all layers alone in the shapes of nine common models, with random numbers, one new token: original, shared reads, ms, and how many times as
fast. The other half of the table, 16 tokens at once, is what `report_shapes.py results/shapes_rtx2060.txt` prints:

| Model | Query heads on key heads, values | 50 | 300 | 1000 | 6000 |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 14 on 2, 64 | 0.312, 0.302, 1.03x | 2.36, 0.359, 6.58x | 7.95, 0.373, 21.31x | 47.5, 0.52, 91.28x |
| Qwen2.5-1.5B | 12 on 2, 128 | 0.294, 0.387, 0.76x | 1.97, 0.45, 4.38x | 6.39, 0.487, 13.12x | 37.9, 0.806, 47.04x |
| Qwen2.5-7B | 28 on 4, 128 | 0.333, 0.501, 0.66x | 1.99, 0.739, 2.69x | 6.42, 0.845, 7.60x | 38.1, 1.79, 21.35x |
| Qwen3-0.6B | 16 on 8, 128 | 0.406, 0.355, 1.14x | 2.04, 0.383, 5.31x | 6.61, 0.575, 11.49x | 39.2, 2.38, 16.49x |
| Qwen3-30B-A3B | 32 on 4, 128 | 0.679, 0.908, 0.75x | 3.39, 1.3, 2.62x | 11, 1.55, 7.09x | 65.1, 3.18, 20.44x |
| Llama-3.1-8B | 32 on 8, 128 | 0.463, 0.447, 1.04x | 2.33, 0.491, 4.74x | 7.56, 0.733, 10.31x | 44.8, 2.82, 15.91x |
| Llama-2-7B | 32 on 32, 128 | 0.475, 0.41, 1.16x | 2.4, 0.859, 2.79x | 7.88, 1.89, 4.18x | 46.9, 10.4, 4.51x |
| Phi-4 | 40 on 10, 128 | 0.597, 0.552, 1.08x | 2.95, 0.63, 4.68x | 9.55, 0.957, 9.98x | 56.7, 4.25, 13.32x |
| LFM2-1.2B | 16 on 8, 64 | 0.087, 0.07, 1.24x | 0.644, 0.083, 7.76x | 2.09, 0.099, 21.13x | 12.4, 0.317, 39.26x |

With 50 tokens before, shared reads take up to 0.23 ms longer in some shapes. That is a few percent of a token at most and does not show in the whole tokens
above. They need 1.4 MiB more of the card's memory. In a chat about a document of 6900 tokens (`results/chat.txt`) the program writes 175 instead of 21 tokens
per second and starts its first answer after 15.5 instead of 25.2 seconds. Told to compute as the original, the fork writes the same words (`results/same.txt`).

Qwen2.5-7B-Instruct-1M (Q4_K_M), all of it on the RTX 2060:

| Tokens before | Original | Shared reads | Blocks, 25% |
|---|---|---|---|
| 1000 | 22.5 | 17.0 | 17.0 |
| 6000 | 55 | 18.2 | 17.4 |
| 12000 | 94 | 19.6 | 17.6 |

## Without a card

The option `--backend cpu` of the fork runs a dense model without an NVIDIA card or driver. The original engine cannot do that: its last step for every
token, the output head, runs on a card. A laptop with an Intel i5-8265U, 4 threads, one token of a reply, everything included, ms. The ways took turns,
three rounds, ten seconds of rest before each; median, and smallest and largest of the rounds:

| Tokens before | Loops of the original | Shared reads, same bits | Blocks, 25% | Blocks, 12.5% |
|---|---|---|---|---|
| 50 | 82 (81-82) | 82 (81-97) | 81 (80-82) | 82 (80-83) |
| 1000 | 96 (90-104) | 91 (85-121) | 86 (83-98) | 90 (83-128) |
| 6000 | 120 (120-121) | 102 (102-109), 1.2x | 85 (84-128), 1.4x | 83 (81-87), 1.4x |
| 12000 | 169 (168-172) | 125 (124-132), 1.4x | 90 (89-91), 1.9x | 84 (84-84), 2.0x |
| 20000 | 233 (233-243) | 185 (158-188), 1.3x | 97 (96-98), 2.4x | 89 (87-92), 2.6x |
| 29982 | 309 (309-317) | 197 (195-198), 1.6x | 109 (108-109), 2.9x | 96 (93-98), 3.2x |

(x) = times as fast as the loops of the original. About 80 ms of every token are matrix products and stay. This processor has no AVX-512, for which the
engine has better code.

One layer alone in the shapes of the nine models (`results/shapes_laptop.txt`): a batch of 16 tokens of a prompt is faster with shared reads in all of them and
at every length, 1.1 to 4.4 times. One new token is 1.2 to 3.1 times as fast from 1000 tokens on where four or more query heads share a key head. Where two
do, it is about a tenth slower in short chats, up to 300 tokens in the shape of Qwen3-0.6B and up to 2000 in that of LFM2, at most 0.06 ms a layer
(`results/shapes_laptop_two_heads.txt`), and 1.1 to 1.7 times as fast from 4000 on. Where none do, as in Llama 2, one token takes the loops of the original,
which are faster then.

A batch of 16 tokens of a prompt, ms:

| Tokens before | Loops of the original | Shared reads, same bits | With 1024 far tokens |
|---|---|---|---|
| 1000 | 1059 | 1170 | 1023 |
| 6000 | 1521 | 1168 | 1023 |
| 12000 | 2404 | 1411 | 1022 |
| 20000 | 3981 | 1766 | 1017 |
| 29982 | 5876 | 2192 | 1013 |

From these, reading 30000 tokens takes 98 minutes with the loops of the original, 49 with shared reads and 32 with far tokens. A laptop that works
without a rest gets hot and slows down: read in one go, the same text took 44 minutes with far tokens. A text of 11992 tokens read in one go took 27
minutes with the loops of the original, 20 with shared reads and 18 with far tokens. That is 1.35 to 1.4 times what the single batches say in all three
ways, so the ratio between them holds. Each way was read once, and some light work ran beside the first two of these.

## Replies

The 26 long chats of this repository, 2700 to 30000 tokens, each read once and answered in every way from the same memory. Two blind readers, Claude
Opus 5.6 and Claude Sonnet 5.6, scored the complete replies: each had a sheet in another order, no key, and took no advice ([judge](judge)). The
yardstick is "other rounding", the shared reads: exact, but added up in another order, which already changes the wording of most replies. Points and
quality are the mean of both readers.

| Attention | 20 chats, single facts: points of 75 | Quality 0-2 | Same meaning as the original | 6 questions about a whole document: points of 31 | Quality 0-2 | Same meaning |
|---|---|---|---|---|---|---|
| Original (reference) | 68 | 1.40 | | 22 | 1.42 | |
| Everything, other rounding | 69 | 1.43 | 11.5 of 20 | 21 | 1.42 | 4 of 6 |
| Blocks, 25% | 68 | 1.50 | 11.5 of 20 | 22.5 | 1.33 | 2 of 6 |
| Blocks, 12.5% | 70.5 | 1.50 | 9 of 20 | 18 | 0.83 | 1 of 6 |

With a quarter read, facts, quality and meaning are what other rounding gives in the 20 chats, of which 16 have 5000 to 7400 tokens. Answers about a whole
document have as many points, but more often other ones than the original; after long texts it is the same (see "Replies after long texts"). With an eighth
read those answers get worse: 95% of the resampled differences in quality lie between -0.92 and -0.17.

The readers agree on the meaning of 125 of 130 replies, scored the same reply alike when it came twice (52 of 52), and found every hidden copy of the
reference. The next word is the one of the original in 98.6% of 2921 places with other rounding, in 96.0% with a quarter read and in 92.7% with an
eighth. All replies are in `results/replies.txt`, all scores in `judge/tally.txt`.

## Reading long texts

RTX 2060, one text from beginning to end, seconds. `--read-far 4096`: every token sees the start, the newest 1024 tokens and 4096 from in between, half of
them where its rare words were said before, the others random.

| Tokens | Original engine | Shared reads | `--read-far 4096` |
|---|---|---|---|
| 15969 | 94 | 38-41 | 39 |
| 19341 | | 52 | 46-48 |
| 23325 | | 65 | 57-58 |
| 29982 | 272 | 88-90 | 74 |
| 120000, for speed only | | 679 | 299 |

So on this card the option saves nothing below about 16000 tokens, a tenth of the time at 20000, a sixth at 30000 and more than half at 120000. The speed no
longer falls with the length: 400 tokens per second at the end of the longest text instead of 118. Even less reading saves little more: 1024 far tokens take
66 to 68 s for 29982 tokens, the start and the newest alone 65. With 1024 the attention of a batch of 16 tokens takes 2.4 ms at any length, instead of 26 ms
with shared reads and 207 ms in the original at 30000 tokens, but the other work of a batch takes about 31 ms and stays.

Without a card 30000 tokens would take 98 minutes with the loops of the original, 49 with shared reads, 38 with 4096 far tokens and 32 with 1024, calculated
from single batches (`results/processor_laptop.txt`, `results/processor_far4096.txt`).

In llama.cpp the words of a whole batch of 512 tokens lead to half of the far tokens. Here a batch has 16. On attention recorded in llama.cpp
(`window.py`, one text, one draw) the error of a head's result is the same whether the newest 16 or up to 512 words lead. But the places that hold at
least 5% of a token's attention are found more often with the batch's own 16, 30 to 74% of them, where random blocks find 5 to 37%. So the rule stays:
the words of the batch.

## Replies after long texts

16 texts of 12000 to 30000 tokens, read in different ways and then answered. Eight have facts hidden in the text, four ask about everything that was read, four
about facts at the start. The same two models read the complete replies, blind and without advice, and agree on the meaning of 150 of 160. Before the replies
with `--read-far 4096` and with guided blocks existed, two limits were set against other rounding: nine tenths of the facts, and three quarters of the replies
that say the same as the original's (`ferrous-fork` REQ-0034 to REQ-0036).

| How the text was read | and answered | Facts, points of 64 | Quality 0-2 | Same meaning as the original's reply, of 16 | Within the limits |
|---|---|---|---|---|---|
| Original (reference) | Original | 44 | 0.97 | | |
| Everything, other rounding | Original | 44 | 1.00 | 13.5 | |
| `--read-far 4096` | Original | 48 | 1.16 | 12 | yes |
| Everything, other rounding | Blocks, 25% | 47 | 1.06 | 9.5 | no |
| `--read-far 4096` | Blocks, 25% | 49 | 1.19 | 10.5 | by less than half a chat |
| 1024, half by rare words | Original | 55 | 1.41 | 7.5 | no |
| 1024 at random | Original | 41 | 0.75 | 6.5 | no |
| 1024 at random, counting 16 times at most | Original | 44 | 0.78 | 2.5 | no |
| Start and newest only | Original | 44 | 0.84 | 6 | no |

- **`--read-far 4096` holds.** As many facts, and nearly as many replies with the meaning of the original's as rounding alone leaves.
- **A quarter of the past does not, for sameness.** The replies have as many facts and are as good, but more of them say something else. Alone, a difference of
  this size could be chance (p 0.14). But the answers about whole documents above point the same way, and so does llama.cpp: 10.5 of 16 against 12 on these
  texts, and 52% against 57% after texts of 60000 and 120000 tokens.
- **Both together are no better than the quarter in them.** 10.5 and 9.5 cannot be told from each other. The limit of 10.1 happens to lie between them.
- **Facts alone do not tell how well a text was read.** Up to this length the end of a text finds them even if nothing in between was read.
- **The original's reply is no gold standard.** It has 44 of 64 points itself, so a reply that corrects it counts as one that says something else. That is the
  case for 1024 far tokens by rare words: 55 points, in no chat fewer than with other rounding. Nobody had expected that, it is one of about two dozen
  comparisons on these sheets, and in llama.cpp the same chats gave 45 points against 49. Why is not known, and nothing in the fork rests on it.

All replies are in `results/reading.txt`. The texts read in the older ways were read on an RTX 3090, the others on an RTX 2060 ([judge](judge)).

## What did not carry over

- **Guided blocks in chats of ordinary length on a card.** After 6000 tokens they save 0.2 of 5.3 ms. Looking back is so fast there that the other 5 ms
  hide it.
- **Most of the gain of far tokens.** They cut the attention of a batch to a tenth, but this engine reads prompts in batches of 16 tokens with 31 ms of
  other work each, so a text of 30000 tokens takes a sixth less time with 4096 far tokens, a quarter less with 1024, and not nine tenths.
- **Larger batches.** Reading 32, 64 or 128 tokens at once is no faster: a text of 15969 tokens takes 41.5 s in batches of 16 and 40.4, 41.0 and 43.7 s in
  larger ones. So the matrix products cost about 2 ms per token however they are grouped. llama.cpp, with batches of 512, reads 30000 tokens in 13.1 s on the
  same card, this engine in 88.
- **The advice to read a quarter of the past.** In texts of 12000 to 30000 tokens it misses the limit for the meaning of the replies here, and on a card it
  saves only 0.7 to 1.9 of 5.8 to 7.5 ms per token there. That does not pay. Without a card a token takes 1.4 to 1.8 times as long without it, so there it
  can be worth the price for somebody who wants speed.
- **The judgement of far tokens led by rare words.** The rule is the same, but 16 words lead 16 tokens here and 512 lead 512 in llama.cpp. What was read
  blind there does not count here, so the replies of this engine were judged by themselves.
- **"The batch that asks for output sees everything."** In llama.cpp that batch has up to 512 tokens and holds the question. Here it has 16, which is too
  few, so the last 256 tokens see everything.
- **The bits of the original on a card.** Its kernel adds up four strands, and they are why it is slow. Shared reads add up in another order, so the last
  bits differ. On the processor they are the same.
- **An idea from a review of the code:** a block that was drawn with a high weight is remembered with too little attention. Correcting that made no reply
  better: the next word was the one of the original in 95.8 instead of 96.0% of the places with a quarter read. The rule stayed as it is.

## Limits

- One small model for the replies, two cards, one laptop. The larger model was only timed.
- The readers of the replies are language models, and 26 and 16 chats cannot settle small differences.
- Texts of more than 30000 tokens were only timed. In llama.cpp, with a 7B model and texts of 60000 and 120000 tokens, 4096 far tokens led by rare words
  kept the facts, 211 of 241 points against 208 with other rounding, but only 38% of the replies said the same as the normal one, with other rounding 57%
  ([FND-0040](https://github.com/rhodium-org/llm-sampling-study/blob/v1.2.1/idd/findings/FND-0040.yml),
  [FND-0044](https://github.com/rhodium-org/llm-sampling-study/blob/v1.2.1/idd/findings/FND-0044.yml)). 1024 random ones lost facts there.
- The comparisons of the long texts are many and not corrected for their number.
- What the original project says about its own speed was not checked.

## Files

| File | What it is |
|---|---|
| `base.sh`, `timing.sh`, `timing_split.sh` | the original engine first; then all ways in turns, a text of 120000 tokens and short chats; then a larger model |
| `shapes.sh` | the attention alone in the shapes of nine common models, the original beside shared reads |
| `processor.sh`, `processor_reading.sh` | whole tokens and batches on a computer without a card; a text read in one go |
| `replies.sh`, `reading.sh` | replies in all ways from the same memory; replies after a text was read in different ways |
| `batches.sh` | does the engine read faster in larger batches? |
| `same.sh`, `chat.sh` | does the fork write the words of the original when told to? the program as a person uses it |
| `window.py` | which words should lead a batch of 16 tokens back, on attention recorded with `reading/record.cpp` of the branch `main` |
| `report.py`, `report_processor.py`, `mksheets.py`, `tally.py` | tables from the timings; sheets for the blind readers; their scores |
| `results/` | what the scripts printed: times, every reply, the tests |
| `judge/` | the sheets, what the readers were told, their scores and the keys |
| `idd/` | the findings as a graph; each links to the claim or rule of the [assessment](../../assessment) that it answers |

To repeat it: build the fork (`cargo build --release`, needs the CUDA compiler but no card), build the tag `fork-base` as `BASE`, and run a script from
the top of the source tree. The model is [Qwen/Qwen2.5-1.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF), and the texts are the
ones of this repository.
