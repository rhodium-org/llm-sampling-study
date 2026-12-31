# Sampling in language models: the methods, whatever engine runs them

A language model looks at everything that was said for every word it writes. Can part of that be left to chance, so that it answers faster and still says
the same? This folder says what the methods are, how they are judged, and what is claimed about them. It names no program and no computer. Each engine
has a folder and a graph of its own under [engines](../engines) that brings the evidence and links to the claims here, for or against.

## Methods

| Method | In one sentence | Exact? |
|---|---|---|
| Shared reads | Query heads that share keys and values read them once instead of once each | yes, up to rounding |
| Guided blocks | For each new word a share of the past is read, in blocks: those that mattered lately for certain, others at random, weighted | no |
| Random butterfly | While a long text is read, every token sees its start, the newest tokens, and random blocks from every doubling of the distance | no |

The rules and their constants are in the items `MTH-0001` to `MTH-0003` of the graph in [idd](idd). An engine that uses other rules says so.

## Claims, and what the engines say

| Claim | [ferrous-llm](../engines/ferrous-llm), Qwen2.5-1.5B | [Strata](https://github.com/rhodium-org/llm-sampling-study/tree/strata-v2/engines/strata), Qwen4-35B-A3B |
|---|---|---|
| `CLM-0001` In long chats, looking back takes most of the time | yes: 185 of 192 ms after 30000 tokens (`FND-0001`) | no: 12 to 20% of a step at 100000 tokens; the model has a search of its own (`FND-0001`) |
| `CLM-0002` Shared reads pay and lose nothing | yes: 26 times as fast on an RTX 2060, 1.6 times on a laptop (`FND-0002`, `FND-0007`) | open: the engine has them already (`FND-0003`) |
| `CLM-0003` With a quarter of the past, replies are as good as with other rounding | yes for facts and quality; answers about a whole document drift more (`FND-0003`) | open: nothing was judged (`FND-0008`) |
| `CLM-0004` An eighth is too little for questions about a whole text | yes (`FND-0004`) | not tried |
| `CLM-0005` What guided blocks save grows with the chat | yes; on a card it shows only in very long chats, without one from about 6000 tokens on (`FND-0005` to `FND-0007`) | no for a quarter of the chat (`FND-0002`), little for less (`FND-0004`) |
| `CLM-0006` With far tokens, the time to read a text grows in proportion to its length | yes (`FND-0008`, `FND-0009`) | it nearly does already (`FND-0006`) |
| `CLM-0007` Read with 1024 far tokens, a text of up to about 30000 tokens keeps its facts, but more replies drift | being judged | open (`FND-0008`) |
| `CLM-0008` Replies drift less when rare blocks count less than their full weight | being judged | not tried |

The claims hold for models whose layers all read their whole past. Qwen4-35B-A3B looks back in 10 of its 40 layers only and chooses there itself what it
reads.

llama.cpp was the first engine; its results are in the findings of the graph [idd](../idd) at the top of this repository and in its README.

## How a method is judged

1. First, what can be won: whole tokens of the unmodified engine at several lengths, and how much of that is attention.
2. Whole tokens beside the unmodified engine *and* the best exact method, from the same memory, in turns.
3. Complete replies, read by two different readers who do not know which is which and get no advice, beside replies that differ from the normal ones in
   rounding only, and a hidden copy.
4. A line of statistics that shows that the method was at work.
5. What did not carry over is reported too.

`tl -C assessment/idd check` validates the graph ([throughline](https://github.com/rhodium-org/throughline)); every item in it was proposed by an
assistant and waits for a person's signature.
