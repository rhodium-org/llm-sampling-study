# llm-sampling-study/blocks

Random reads in whole blocks of neighbouring tokens, so that memory is still read in order. Every block serves the 6 heads that share it.
Blocks that held attention when last read are likely to be drawn, every other block has a small chance, and a drawn block counts
1/probability, so the expected sums stay right. 100% = exact attention that already reads every key only once for the sharing heads.

- 25% of the blocks (16 tokens each) find 99.4% of the needles (keys with 5% of a head's attention) at an error of 0.033. Yardsticks:
  the 0.1% cut (0.022) kept the replies as good as exact, the 1% cut (0.109) lost 2 of 27 facts.
- Purely random blocks are not enough (74% of the needles): the memory of where attention was does the work, the weights nearly halve the error.
- Reading time, i5-8265U, 4 threads, keys only, made-up keys, no choosing of blocks included: `read.cpp`

| ms, 28 layers | 6400 tokens | 30000 tokens |
|---|---|---|
| exact, head by head, like the engine | 14.6-15.6 | 96-100 |
| exact, shared | 4.8-5.0 | 22.6-22.7 |
| 25%, single random keys | 3.0-3.1 | 14.0-14.2 |
| 25%, random blocks of 16 | 1.4 | 7.0 |
| 25%, random blocks of 64 | 1.3-1.4 | 6.2 |

Replies, whole tokens in the engine, the cost of choosing blocks and values were tested later, see the README one level up. Not tested: other models. The error is a mean; single heads can be worse.

`blocks.py --test`; `blocks.py out.json recording.npz` (recordings from ../track); `blocks.py --report out/*.json`

All 16 conversations, every 4th layer, up to 60 reply tokens. track- = without weights. oracle = best blocks known in advance.

| Method | Tokens per block | Read | Attention seen | Needles seen | Error |
|---|---|---|---|---|---|
| cut 0.001 | 1 | 100.0% | 100.0% | 100.0% | 0.022 |
| cut 0.01 | 1 | 100.0% | 100.0% | 100.0% | 0.109 |
| cut 0.05 | 1 | 100.0% | 100.0% | 100.0% | 0.331 |
| random | 16 | 12.5% | 65.5% | 69.1% | 0.300 |
| track | 16 | 12.5% | 88.2% | 98.7% | 0.061 |
| track- | 16 | 12.5% | 88.4% | 98.9% | 0.090 |
| oracle | 16 | 12.5% | 93.4% | 100.0% | 0.046 |
| random | 16 | 25.0% | 70.5% | 73.7% | 0.245 |
| track | 16 | 25.0% | 91.9% | 99.4% | 0.033 |
| track- | 16 | 25.0% | 92.0% | 99.4% | 0.057 |
| oracle | 16 | 25.0% | 96.1% | 100.0% | 0.025 |
| random | 16 | 50.0% | 80.2% | 82.3% | 0.161 |
| track | 16 | 50.0% | 96.3% | 99.9% | 0.013 |
| track- | 16 | 50.0% | 96.3% | 99.9% | 0.025 |
| oracle | 16 | 50.0% | 98.6% | 100.0% | 0.009 |
| random | 64 | 12.5% | 79.8% | 91.3% | 0.143 |
| track | 64 | 12.5% | 87.3% | 98.8% | 0.067 |
| track- | 64 | 12.5% | 87.5% | 98.9% | 0.092 |
| oracle | 64 | 12.5% | 91.5% | 100.0% | 0.056 |
| random | 64 | 25.0% | 82.6% | 92.4% | 0.114 |
| track | 64 | 25.0% | 90.9% | 99.4% | 0.037 |
| track- | 64 | 25.0% | 91.0% | 99.4% | 0.061 |
| oracle | 64 | 25.0% | 94.7% | 100.0% | 0.032 |
| random | 64 | 50.0% | 88.5% | 95.1% | 0.075 |
| track | 64 | 50.0% | 95.4% | 99.8% | 0.016 |
| track- | 64 | 50.0% | 95.5% | 99.8% | 0.028 |
| oracle | 64 | 50.0% | 97.9% | 100.0% | 0.012 |
