# Strata with Qwen4-35B-A3B: little left to win

[Strata](https://github.com/Niko1221/Strata) is an inference engine in C++ and CUDA (MIT licence). The question was whether the three methods of the
[assessment](../../assessment/idd) can make long chats with Qwen4-35B-A3B faster in it: shared reads, guided blocks for replies, and a random butterfly
for reading long texts. The fork [rhodium-org/strata](https://github.com/rhodium-org/strata) (branch `sampled-attention`) holds the requirements and the
reasons. The engine in it is unchanged, because the first step, writing down what can be won, already gave the answer.

## In short

- **Shared reads are in the engine already.** Every key and value is loaded once for the 8 query heads that share it.
- **The model picks what it reads, and it reads very little.** Only 10 of its 40 layers look back at the chat. Each of them searches the whole chat for
  every token and then reads the 2,050 best tokens, in a chat of 10,000 tokens as in one of 130,000. Guided blocks would read a quarter of the chat: 25,000
  of 100,000 tokens, 12 times as much.
- **Looking back takes 15% of a step of a reply at 100,000 tokens** (1.4 of 9.0 ms), and 9% at 30,000. If it cost nothing at all, replies would be
  1.18 times as fast. In ferrous-llm, where these methods paid, it was 96% at 30,000 tokens (a small model on
  an RTX 2060).
- **No method could win a tenth of a step.** The best single one could win 5.5%, before the time it needs itself.
- **Reading a prompt slows down a little towards the end.** Of the 14.0 seconds for 100,000 tokens in one go, 1.5 seconds (11%) come from that. The random
  butterfly could win part of them, but so could settings the engine has, which change no reply. Those come first, and they are not tried yet.
- Nothing was built, so there were no replies to judge.

## Where the time of a step goes

One step is one pass of the model. It gives one token, and those of the drafted tokens that turn out right: 1.28 tokens on average here. Two RTX 3090 share
the layers. Milliseconds per step, from 12,077 replies:

| Tokens in the chat | Step | Everything else | Reading the 2,050 chosen tokens | Searching the chat | Fetching from main memory |
|---|---|---|---|---|---|
| 8,000 to 12,000 | 8.14 | 7.45 | 0.58 | 0.07 (0.8%) | 0.03 (0.4%) |
| 28,000 to 32,000 | 8.43 | 7.63 | 0.58 | 0.20 (2.3%) | 0.01 (0.1%) |
| 55,000 to 65,000 | 8.68 | 7.64 | 0.58 | 0.40 (4.6%) | 0.06 (0.7%) |
| 95,000 to 105,000 | 9.03 | 7.66 | 0.58 | 0.66 (7.3%) | 0.12 (1.3%) |
| 115,000 to 125,000 | 9.01 | 7.51 | 0.58 | 0.76 (8.5%) | 0.15 (1.6%) |

The parts come from a fit. Without any fit, among replies with 0.2 to 0.4 drafted tokens per step, a step takes 7.50 ms in chats below 2,000 tokens, 7.83
at 20,000 to 32,000 and 8.35 at 95,000 to 105,000.

The service keeps the keys and values of 32,768 tokens per layer on the cards, those used last, and the rest in main memory. That was the one place where
reading fewer blocks might have paid. It does not: at 100,000 tokens 3.4% of the blocks come from main memory, and that takes 0.12 ms.

## What each method could win at most

At 95,000 to 105,000 tokens, before the time the method needs itself:

| Method | At most | Why it is not built |
|---|---|---|
| Shared reads | nothing | they are there |
| Guided blocks over the whole chat | nothing | the model reads a twelfth of what they would read |
| Guided blocks among the 2,050 chosen tokens, a quarter of them | 0.44 ms, 4.9% | choosing took 0.3 to 0.8 ms per token in ferrous-llm |
| Searching a quarter of the chat | 0.49 ms, 5.5% | the same, and the model would read other tokens than it was trained to |
| Leaving out what lies in main memory | 0.12 ms, 1.3% | more memory on the card does it without leaving anything out |
| Random butterfly for reading, 2,304 tokens instead of 2,050 | part of 11% of the reading time | exact settings may win the same part |

The three for replies together could win 1.05 ms (12%), before the time they need themselves.

## Reading a prompt

From 824 prompts with 8,000 new tokens or more:

| Place in the text | ms per 1,000 tokens | Tokens per second |
|---|---|---|
| 20,000 to 33,000 | 115 | 8,670 |
| 33,000 to 50,000 | 127 | 7,870 |
| 50,000 to 70,000 | 133 | 7,500 |
| 70,000 to 90,000 | 142 | 7,040 |
| 90,000 to 131,000 | 157 | 6,350 |

A long prompt costs 0.6 seconds on top, whatever its length. A turn with only 500 to 1,500 new tokens takes 0.41 seconds in all after 10,000 to 30,000
tokens, and 0.48 after 90,000 to 110,000.

The slowdown has two causes in the source: the search, which goes over a longer chat, and copying. The engine reads a prompt in parts of 4,096 tokens, and
for each part it copies all older keys and values from main memory again, for each of the 10 layers: 1.06 GB per part at 100,000 tokens. The log gives only
the sum of both. If the copies run at the speed at which replies fetch (11 GB per second), they are about half of the slowdown.

## Exact settings that have not been tried

They change no reply. None of them was timed here, because the cards have other work. What the original project reports is in brackets.

| Setting | What it does |
|---|---|
| a larger `--kv-resident` | keeps more of the chat on the cards. All 131,072 tokens need 1 GiB more for each open conversation |
| `STRATA_KV_PREFETCH=1` | copies for the next layer while the current one computes (4 to 5% faster at 32,000 and 64,000 tokens, other model and card) |
| `STRATA_SELECT_TWO_PASS=1` | searches roughly first and exactly only where it matters, when reading a prompt (2% faster at 128,000 tokens on an RTX 3090) |

## How this was measured

From the log of a service that runs this model for other work: engine 0.1.94 (release v0.2.42), Qwen4-35B-A3B UD-Q6_K_XL, two RTX 3090 with the layers split
between them, keys and values in 8 bits, `--prefill 4096 --spec 2 --kv-resident 32768 --max-context 131072`. The engine writes one line of numbers for every
request, and one with the blocks it had to fetch. Only these lines were read, no text of anyone. Nothing was sent to the service and nothing ran on its cards.

A log mixes many things, so they were taken apart:

- **Drafts.** The number of drafted tokens per step is a term of the fit (1.1 ms each).
- **Several requests at once.** A request that joins others writes one token in this log and goes on elsewhere, so the replies counted here ran alone.
- **Versions and restarts.** Every start of the engine is looked at by itself. The table above is start 21, the evenest one: a reply lies 0.08 ms from the fit.
  In two other long starts of the same version it is 0.4 and 0.6 ms, and a step takes 2 ms longer, for reasons the log does not tell.
- **Different kinds of chats.** Every conversation was also compared with itself only, as it grew. Searching then takes 0.55 ms per 100,000 tokens in start 21
  (95% range 0.52 to 0.58), and 0.68 and 0.98 ms in the two others.

`test_report.py` sends made-up lines with known costs through the same scripts, and they find these costs again.

## Limits

- One service with one setting. The parts of a step come from a fit to its log, not from a program that was changed and timed in turns.
- Reading the chosen tokens rests on 34 chats that are shorter than 2,051 tokens. The 95% range is 0.46 to 0.69 ms.
- The older starts are noisier. One of them, version 0.1.93 with 9 conversations, shows a search of 0.9 to 3.2 ms per 100,000 tokens.
- The longest chats have 128,000 tokens. If the search goes on growing like this, it takes 3.3 of 11.5 ms (29%) at 500,000 tokens. For such chats the question
  should be asked again.
- The source was read in version 0.1.94, the one in use, and its documents in 0.1.100. Newer versions may search faster.

## Files

| File | What it is |
|---|---|
| `read_log.py` | the numbers of every request from an engine log, and nothing else |
| `report.py` | the tables above and the fits behind them |
| `test_report.py` | known costs are found again |
| `results/` | what `report.py` printed for the three long starts of version 0.1.94 |
| `idd/` | the findings as a graph; each links to the claim or rule of the [assessment](../../assessment/idd) that it answers |

To repeat it with your own log: `python3 read_log.py LOG rows.json`, then `python3 report.py rows.json`. The numbers of single requests are not published here,
because they show how someone uses a private service.
