# llm-sampling-study/gpu

Do the approximations that work on a processor also pay off on a graphics card? Guided blocks do, inside the engine's own CUDA attention;
sampling single tokens and coarse weights do not.

## Guided blocks in the engine

The code is in [rhodium-org/llama.cpp](https://github.com/rhodium-org/llama.cpp), branch `output-elimination` (`--attn-blocks`). The engine's
attention kernels read the chosen blocks and report how much attention each one got; the processor chooses the blocks once per token for
all layers.

The attention alone, 28 layers of Qwen2.5-1.5B, RTX 2060, made-up data, ms (`rows_bench.cpp`, `results/rows_bench.txt`; with the report):

| Memory | Tokens before | Normal | 25% | 12.5% |
|---|---|---|---|---|
| F16  | 6144   | 1.0  | 0.6 | 0.4 |
| F16  | 30208  | 3.2  | 1.5 | 1.0 |
| F16  | 60160  | 5.9  | 2.2 | 1.5 |
| F16  | 119808 | 11.2 | 3.9 | 2.2 |
| Q8_0 | 30208  | 7.8-7.9 | 2.7-2.8 | 1.6 |
| Q8_0 | 60160  | 15.4-15.8 | 5.3 | 2.9 |

Whole tokens with everything on the card (Q4_K_M), ms, two rounds (`card_timing.sh`, `results/timing.txt`). 60000 and 120000 are a chat of 30000
put into the memory two and four times, for speed only:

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

Of that, choosing the blocks takes 0.5 ms at 30000 tokens and 0.9 ms at 120000. In a first version it took 0.9 and 3.8 ms
(`results/first_timing.txt`).

Complete replies to 26 long chats (`card_replies.sh`, `results/replies.txt`) pick the same next word as the normal attention in 96.9% of the places
with a quarter read and 93.2% with an eighth; when only the rounding differs it is 98.8%.

```sh
gpu/node.sh          # builds the engine with CUDA and runs its tests; run from the top of the llama.cpp tree
gpu/card_timing.sh   # whole tokens; needs the card alone, 15 minutes
gpu/card_replies.sh folder   # complete replies to the long chats
```

## Kernels of our own

The first experiments. The kernels are written as Vulkan compute
shaders and timed with the GPU's own clock on real weights, activations, keys and values of Qwen2.5-1.5B-Instruct.
Every result is checked against the exact answer. It is a benchmark, not a part of the engine.

```sh
./build.sh
python capture.py model_dir tokens.txt 5126,15000,30000    # real inputs, writes d<size>/
ln -s d5126 d; python mkmlp.py model_dir/model.safetensors
D=d30000 python bench.py attn        # Vulkan; VKRUN_DEVICE=name picks a card
D=d30000 python cudabench.py         # CUDA, the same attention kernels; needs cupy
python bench.py mlp
```

The runner refuses software renderers. Data lies in the card's own memory, and all choices are made on the GPU.

### Discrete cards

Attention for one new token, 4 layers, F16 keys and values, ms (median of 200 runs, range over rounds and repeated runs).
"Shared" reads keys, and in exact attention values, once for the 6 query heads that use them; "best exact" is the fastest exact variant.

| | Tokens | exact, head by head | best exact | sampled 0.001, best | gain over best exact |
|---|---|---|---|---|---|
| RX 5700 XT, Vulkan | 5126  | 0.70-0.74 | 0.70-0.74 | 0.59-0.60 | 1.2 |
| RX 5700 XT, Vulkan | 15000 | 1.38-1.43 | 1.09-1.10 | 0.79-1.10 | 1.0-1.4 |
| RX 5700 XT, Vulkan | 30000 | 3.20-3.21 | 2.03-2.05 | 1.42-1.43 | 1.4 |
| RTX 2060, Vulkan   | 5126  | 0.44-0.48 | 0.44-0.48 | 0.36-0.37 | 1.2-1.3 |
| RTX 2060, Vulkan   | 15000 | 1.20-1.23 | 1.20-1.23 | 0.54-0.62 | 2.0-2.3 |
| RTX 2060, Vulkan   | 30000 | 2.94-3.05 | 2.36-2.44 | 0.95-0.99 | 2.4-2.5 |
| RTX 2060, CUDA     | 5126  | 0.24-0.25 | 0.24-0.25 | 0.20 | 1.2 |
| RTX 2060, CUDA     | 15000 | 0.96-0.97 | 0.46 | 0.36-0.37 | 1.3 |
| RTX 2060, CUDA     | 30000 | 2.81-2.85 | 0.86 | 0.66 | 1.3 |

Error of the 0.001 cut: 0.01-0.04. Vulkan and CUDA pick the same values and give the same errors.

**None of this beats llama.cpp itself.** Whole tokens with the stock engine (b13849, Q4_K_M, flash attention), and what the
sampled kernels above would need for all 28 layers (7 times the 4 layers, without the projections around them):

| Tokens | RX 5700 XT, Vulkan: whole token | grown since 0 | sampled x 7 | RTX 2060, CUDA: whole token | grown since 0 | sampled x 7 |
|---|---|---|---|---|---|---|
| 0     | 4.9 ms |     |     | 5.2 ms |     |     |
| 5126  | 5.7 ms | 0.9 | 4.2 | 5.7 ms | 0.5 | 1.4 |
| 15000 | 7.0 ms | 2.2 | 5.5-7.7 | 6.7 ms | 1.4 | 2.5 |
| 30000 | 9.5 ms | 4.6 | 9.9-10.0 | 8.1 ms | 2.9 | 4.6 |

So the large gain on the RTX 2060 under Vulkan is a gain over a slow exact kernel: the same card needs 0.86 instead of 2.36 ms
for the same exact answer under CUDA. Sampling could only pay off inside the engine's own attention, and there it could save no
more than the part of the growth that goes into values.

Coarse weights plus correction lose on both cards (12 matrices, 4 layers): standard 4-bit 0.86-0.87 ms on the RX 5700 XT and
0.98-1.00 ms on the RTX 2060, coarse with SHARE = 0.15 1.28-1.51 and 1.57-1.77 ms.

`cudabench.py` also computes the answer with CuPy's own matrix product (`blas_f32`) as an independent check. It is not a tuned path, so ignore its time.

### Integrated GPU

Intel UHD Graphics 620 (integrated, shares memory with the CPU), 4 layers, median of 40 runs, two rounds.

Attention for one new token after 5126 tokens, F16 keys and values:

| | Values read | Error | ms |
|---|---|---|---|
| exact                 | 100%     | 0.000       | 3.93-3.94 |
| cut 0.001, dropped    | 0.7-1.1% | 0.05-0.09   | 2.54-2.55 |
| cut 0.001, sampled    | 1.6-2.3% | 0.01-0.02   | 2.62-2.63 |
| cut 0.01, sampled     | 0.4-0.6% | 0.06-0.13   | 2.53-2.57 |

Exact attention with shared reads takes 3.00-3.10 ms and sampling with shared key reads 2.21-2.36 ms, so the fair gain here is 1.3-1.4.
Reading the values falls from 1.5 to 0.2 ms. Scoring all keys (1.7 ms) is now the largest part.

Feed-forward matrices (12 matrices, 4 layers):

| | Error | ms |
|---|---|---|
| standard 4-bit          | 0.09 | 4.8-4.9 |
| 2-bit only              | 0.34 | 4.2-4.3 |
| coarse, SHARE = 0.10    | 0.17 | 5.5 |
| coarse, SHARE = 0.15    | 0.15 | 5.8 |
| coarse, SHARE = 0.25    | 0.12 | 6.5 |

The coarse weights do not pay off here: this GPU is limited by arithmetic, so half the bits save little time.

For scale: with the Vulkan backend of llama.cpp this model takes 124 ms per token in an empty context and 151 ms after 4096
tokens, so on this GPU the attention cut would save only a few percent of a token. The CPU takes about 50 ms in an empty context.
