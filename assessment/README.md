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
| Rare words | The same, but half of the blocks from in between are those that hold the rarest words of what is being read, and no random block counts more than 16 times | no |

The rules and their constants are in the items `MTH-0001` to `MTH-0004` of the graph in [idd](idd). An engine that uses other rules says so.

## Claims, and what the engines say

| Claim | [llama.cpp](https://github.com/rhodium-org/llm-sampling-study/tree/v1.2.1/idd), Qwen2.5-1.5B and 7B | [ferrous-llm](../engines/ferrous-llm), Qwen2.5-1.5B | [Strata](https://github.com/rhodium-org/llm-sampling-study/tree/strata-v2/engines/strata), Qwen4-35B-A3B |
|---|---|---|---|
| `CLM-0001` In long chats, looking back takes most of the time | yes: all but about 50 of 463 ms after 30000 tokens on a laptop (`FND-0022`) | yes: 185 of 192 ms after 30000 tokens (`FND-0001`) | no: 12 to 20% of a step at 100000 tokens; the model has a search of its own (`FND-0001`) |
| `CLM-0002` Shared reads pay and lose nothing | yes: after 30000 tokens 3 times as fast on a laptop (`FND-0009`, `FND-0022`), 4.5 times on a desktop processor (`FND-0043`) | yes: 26 times as fast on an RTX 2060, 1.6 times on a laptop (`FND-0002`, `FND-0007`) | open: the engine has them already (`FND-0003`) |
| `CLM-0003` With a quarter of the past, replies are as good as with other rounding | yes: 92.5 of 106 points against 88 up to 30000 tokens (`FND-0021`), 204.5 of 241 against 208 at 60000 and 120000 with the 7B model (`FND-0041`), where 52% keep the meaning of the normal reply, with other rounding 57%, which can be chance (`FND-0044`) | yes for facts and quality; answers about a whole document drift more (`FND-0003`) | open: nothing was judged (`FND-0008`) |
| `CLM-0004` An eighth is too little for questions about a whole text | yes (`FND-0021`) | yes (`FND-0004`) | not tried |
| `CLM-0005` What guided blocks save grows with the chat | yes: twice as fast as shared reads after 30000 tokens on a laptop, 2.9 times after 120000 (`FND-0022`), much the same on a desktop processor (`FND-0043`); on a card from 6000 tokens on (`FND-0024`) | yes; on a card it shows only in very long chats, without one from about 6000 tokens on (`FND-0005` to `FND-0007`) | no for a quarter of the chat (`FND-0002`), little for less (`FND-0004`) |
| `CLM-0006` With far tokens, the time to read a text grows in proportion to its length | yes (`FND-0031`, `FND-0038`) | yes (`FND-0008`, `FND-0009`) | it nearly does already (`FND-0006`) |
| `CLM-0007` Read with 1024 far tokens, a text of up to about 30000 tokens keeps its facts, but more replies drift | yes: 49 of 64 points with both, 8.5 of 16 meanings kept instead of 12.5 (`FND-0030`, `FND-0034`) | being judged | open (`FND-0008`) |
| `CLM-0008` Replies drift less when rare blocks count less than their full weight | no: 6 of 16 meanings kept instead of 8.5, which is within chance (`FND-0034`) | being judged | not tried |
| `CLM-0009` With 4096 far tokens, half of them by rare words, a long text keeps its facts, but more replies change their meaning | yes: 50 of 64 points against 49 up to 30000 tokens (`FND-0034`), 211 of 241 against 208 at 60000 and 120000 with the 7B model (`FND-0040`), where 38% keep the meaning of the normal reply, with other rounding 57% (`FND-0044`) | being judged, up to 30000 tokens | not tried |
| `CLM-0010` Both together, 4096 far tokens and a quarter of the past, keep the facts of a long text, but more replies change their meaning | yes: 50 of 64 points against 49 up to 30000 tokens (`FND-0035`), 200.5 of 241 against 208 at 60000 and 120000, where 38% keep the meaning, with other rounding 57%, and 3.5 of 60 replies are broken (`FND-0042`, `FND-0044`) | being judged, up to 30000 tokens | not tried |

The claims hold for models whose layers all read their whole past. Qwen4-35B-A3B looks back in 10 of its 40 layers only and chooses there itself what it
reads.

llama.cpp was the first engine. Its findings are in the graph `idd` at the top of this repository, on the branch `main`, and do not link to these claims
yet. Random blocks alone are not for texts of 60000 tokens and more: there they lost facts, 89.5 of 121 points against
103.5 with other rounding (`FND-0037`).

## How a method is judged

1. First, what can be won: whole tokens of the unmodified engine at several lengths, and how much of that is attention.
2. Whole tokens beside the unmodified engine *and* the best exact method, from the same memory, in turns.
3. Complete replies, read by two different readers who do not know which is which and get no advice, beside replies that differ from the normal ones in
   rounding only, and a hidden copy.
4. A line of statistics that shows that the method was at work.
5. What did not carry over is reported too.

`tl -C assessment/idd check` validates the graph ([throughline](https://github.com/rhodium-org/throughline)); every item in it was proposed by an
assistant and waits for a person's signature.
