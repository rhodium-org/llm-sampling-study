# Strata with Qwen4-35B-A3B: the methods do not fit as they are, and a log cannot settle the rest

[Strata](https://github.com/Niko1221/Strata) is an inference engine in C++ and CUDA (MIT licence). The question was whether the three methods of the
[assessment](../../assessment/idd) can make long chats with Qwen4-35B-A3B faster in it: shared reads, guided blocks for replies, and a random butterfly
for reading long texts. The fork [rhodium-org/strata](https://github.com/rhodium-org/strata) (branch `sampled-attention`) holds the requirements and the
reasons. The engine in it is unchanged. The first step, writing down what can be won, showed that the methods as they are do not fit this model, and that the
log of a running engine is not enough to decide about the rest.

## In short

- **Shared reads are in the engine already.** Every key and value is loaded once for the 8 query heads that share it.
- **The model picks what it reads, and it reads very little.** Only 10 of its 40 layers look back at the chat. Each of them searches the whole chat for
  every token and then reads the 2,050 best tokens, in a chat of 10,000 tokens as in one of 130,000. Guided blocks would read a quarter of the chat: 25,000
  of 100,000 tokens, 12 times as much.
- **What is left to save in a reply is roughly a tenth to a fifth of a step at 100,000 tokens**, if the model did without its own search: 11 to 13% in the
  start of the engine with the most even times, 16 to 20% in two others. At 30,000 tokens it is 5 to 7% and 10 to 14%.
- **That is before the time a method needs itself.** In ferrous-llm, choosing what to read takes 0.3 ms per token at 30,000 tokens and 0.8 ms at 120,000.
  If it cost as much here, 3 to 5% would be left at 100,000 tokens in the most even start, and 10 to 14% in the two others. What it would really cost here,
  and what the replies would be worth, is not known.
- **Reading a prompt** of 100,000 tokens in one go takes 14.0 seconds, and 1.5 to 2.4 of them (11 to 17%) come from the text getting longer. Far tokens
  could win part of that, but settings the engine has may win the same part without changing a reply.
- Nothing was built, nothing was timed on a card, and no replies were judged. The engine has clocks of its own that would settle what the log cannot.

For comparison: in ferrous-llm with shared reads, a small model on an RTX 2060 spends 35% of a token on looking back at 30,000 tokens and 69% at 120,000,
because it reads everything. There, sampling made replies 1.3 and 1.9 times as fast.

## Where the time of a step goes

One step is one pass of the model. It gives one token, and those of the drafted tokens that turn out right: 1.28 tokens on average here. Two RTX 3090 share
the layers. Milliseconds per step, from 12,782 replies:

| Tokens in the chat | Step | Reading the 2,050 chosen tokens | The search, whatever the length | The search, growing with the chat | Fetching from main memory | All of it |
|---|---|---|---|---|---|---|
| 8,000 to 12,000 | 8.24 | 0.16 to 0.28 | 0.06 to 0.10 | 0.11 | 0.10 | 5 to 7% |
| 28,000 to 32,000 | 8.49 | 0.16 to 0.30 | 0.06 to 0.11 | 0.27 | 0.01 | 6 to 8% |
| 55,000 to 65,000 | 8.69 | 0.16 to 0.30 | 0.06 to 0.10 | 0.43 | 0.06 | 8 to 10% |
| 95,000 to 105,000 | 9.04 | 0.16 to 0.30 | 0.06 to 0.11 | 0.72 | 0.11 | 12 to 14% |
| 115,000 to 125,000 | 9.06 | 0.16 to 0.27 | 0.06 to 0.10 | 0.86 | 0.14 | 13 to 15% |

There are two numbers because a drafted token goes through the model too. The log cannot tell what it costs to read and search for it, so the first number
says nothing and the second as much as for the first token of a step. The parts come from a fit. Without any fit, among replies with 0.2 to 0.4 drafted
tokens per step, a step takes 7.83 ms in chats of 8,000 to 32,000 tokens and 8.35 in chats of 95,000 to 105,000.

What each layer needs in any chat, such as its matrix products and the start of its kernels, is not in these parts. None of the methods would save it. The
search runs beside other work of the same layer. What it hides there costs no time, and the log shows only the rest, which is what a faster search could win.

The service keeps the keys and values of 32,768 tokens per layer on the cards, those used last, and the rest in main memory. That was the one place where
reading fewer blocks might have paid. It does not: at 100,000 tokens 3.4% of the blocks come from main memory, and that takes 0.11 ms, 1% of a step.

## What each method could win

At 95,000 to 105,000 tokens, before the time the method needs itself, as a share of a step. Three starts of the same version with the same settings; in
brackets the 95% range.

| Method | Start 21, the most even | Start 20 | Start 16 |
|---|---|---|---|
| A quarter of the chosen tokens is read | 1 to 2% (0 to 5%) | 4 to 6% (0 to 10%) | 0% (0 to 7%) |
| A quarter of the chat is searched | 6% (5 to 6%) | 8% (6 to 9%) | 10% (8 to 12%) |
| No search, memory and chance choose | 9% (8 to 11%) | 11% (9 to 19%) | 17 to 20% (12 to 25%) |
| Nothing is fetched from main memory | 1% (1 to 1%) | 1% (1 to 1%) | 1% (1 to 1%) |
| The first, the third and the fourth together | 11 to 13% (10 to 14%) | 16 to 18% (11 to 22%) | 18 to 20% (14 to 25%) |

Why nothing was built on that:

- In start 21 the three together are 1.0 to 1.2 ms per step, and choosing alone took 0.3 to 0.8 ms per token in ferrous-llm.
- Quality is doubtful. In a model that reads everything, an eighth of the chat was already too little for questions about a whole text (assessment CLM-0004).
  Here a token would read a fiftieth of 100,000 tokens, and the search that picks the right ones, which the model was trained with, would be gone.

## Reading a prompt

From 824 prompts with 8,000 new tokens or more:

| Place in the text | ms per 1,000 tokens | Tokens per second |
|---|---|---|
| 0 to 10,000 | 140 | 7,160 |
| 10,000 to 20,000 | 123 | 8,130 |
| 20,000 to 33,000 | 115 | 8,670 |
| 33,000 to 50,000 | 127 | 7,870 |
| 50,000 to 70,000 | 133 | 7,500 |
| 70,000 to 90,000 | 142 | 7,040 |
| 90,000 to 131,000 | 157 | 6,350 |

A long prompt costs 0.6 seconds on top, whatever its length. A turn with only 500 to 1,500 new tokens takes 0.41 seconds in all after 10,000 to 30,000
tokens, and 0.48 after 90,000 to 110,000.

Of the 14.0 seconds for 100,000 tokens, 1.5 are more than if every token were read as fast as those at 20,000 to 33,000. If the slowdown begins with the
first token, it is 2.4 seconds. It has two causes in the source. One is the search, which goes over a longer chat. The other is copying: the engine reads a
prompt in parts of 4,096 tokens, and for each part it copies all older keys and values from main memory again, 1.06 GB for the 10 layers together at 100,000
tokens. The log gives only the sum of both. Far tokens need no search and little copying, so they could win most of it at best. They would read 2,304 tokens
where the model reads 2,050.

## What would settle it

The service belongs to other work, so all of this waits for its owner. The cheapest comes first.

1. **The engine's own clocks.** With `STRATA_DECODE_TIMING=1`, `STRATA_VERIFY_PROFILE=1` and `STRATA_PREFILL_TIMING=1` in its environment, the engine writes
   after each request how long the parts took, also on the card. That needs one restart, and ordinary requests do the rest. By its documents this slows
   replies a little.
2. **Settings that should change no reply.** One restart each. None of them was tried here. In brackets what the original project reports.
3. **A build that reads 512 tokens instead of 2,048.** It shows what reading less can win. The budget looks like one constant in the source, but this was not
   built. It needs the cards to itself, because a second copy of the model does not fit beside the service.

| Setting | What it does |
|---|---|
| the whole chat on the cards, without `--kv-resident` | no copying and no fetching. 1 GiB more for each open conversation of 131,072 tokens. A window that is only larger does not help prompts: as long as part of a chat may be in main memory, everything is copied |
| `STRATA_KV_PREFETCH=1` | copies for the next layer while the current one computes (4 to 5% faster at 32,000 and 64,000 tokens, other model and card) |
| `STRATA_SELECT_TWO_PASS=1` | when reading a prompt, searches roughly first and exactly only where it matters (2% faster at 128,000 tokens on an RTX 3090) |

## How this was measured

From the log of a service that runs this model for other work: engine 0.1.94 (release v0.2.42), Qwen4-35B-A3B UD-Q6_K_XL, two RTX 3090 with the layers split
between them, keys and values in 8 bits, `--prefill 4096 --spec 2 --batch 6 --kv-resident 32768 --max-context 131072`. The engine writes one line of numbers
for every request, and one with the blocks it had to fetch. Only these lines were read, no text of anyone. Nothing was sent to the service and nothing ran on
its cards.

A log mixes many things, so they were taken apart:

- **Drafts.** The number of drafted tokens per step is a term of the fit (1.1 ms each).
- **Several requests at once.** A request that joins others writes one token in this log and goes on elsewhere, so the replies counted here ran alone.
- **Short replies.** They are faster per step than long ones, for a reason the log does not tell. That is a term too, because most replies in short chats are
  short.
- **Versions and restarts.** Every start of the engine is looked at by itself. In start 21 a reply lies 0.07 ms from the fit. In the two others it is 0.4 and
  0.7 ms, and a step takes 2 ms longer, for reasons the log does not tell.
- **Different kinds of chats.** Every conversation was also compared with itself only, as it grew. A step then grows by 0.55 ms per 100,000 tokens in start 21
  (95% range 0.52 to 0.58), and by 0.68 and 0.98 ms in the two others.

`test_report.py` sends made-up lines with known costs through the same scripts, and they find these costs again. An independent reader of a first version
found that it took the fixed cost of the search for reading, compared short replies with long ones and forgot what drafted tokens read. This is the corrected
version, which nobody has checked again.

## Limits

- One service with one setting. The parts of a step come from a fit to its log, not from a program that was changed and timed in turns.
- The 95% ranges say how much the numbers change from one stretch of the log to another. They do not say whether the fit has the right form. The independent
  reader tried other forms and found 13 to 19% for all of looking back in start 21, where the table has 12 to 14%.
- What does not grow with the chat rests on 26 short chats in start 21, and on 14 and 12 in the others. It cannot be told apart well from the rest of a step.
- The search gets dearer faster than the chat grows: 0.3 ms per 100,000 tokens at 30,000, and 0.8 at 110,000. If it goes on like that, it takes a third of a
  step at 500,000 tokens. For such chats the question should be asked again. The longest here have 128,000.
- The source was read in version 0.1.94, the one in use, and its documents in 0.1.100. Newer versions may search faster.
- What the original project says about its settings was not checked.

## Files

| File | What it is |
|---|---|
| `read_log.py` | the numbers of every request from an engine log, and nothing else |
| `report.py` | the tables above and the fits behind them |
| `test_report.py` | known costs are found again |
| `results/report.txt` | what `report.py` printed |
| `idd/` | the findings as a graph; each links to the claim or rule of the [assessment](../../assessment/idd) that it answers |

To repeat it with your own log: `python3 read_log.py LOG rows.json`, then `python3 report.py rows.json`. The numbers of single requests are not published here,
because they show how someone uses a private service.
