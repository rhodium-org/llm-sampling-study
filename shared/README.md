# llm-sampling-study/shared

Does reading keys and values once for the 6 query heads that share them speed up exact attention on the CPU? (REQ-0010)

    ../.venv/bin/python dump.py ../track/rec/long1.npz d && ./build.sh
    ./bench d f16 6833 11       # cache format, cells, rounds; a 5th argument repeats the cells

Intel i5-8265U, 4 threads, Qwen2.5-1.5B-Instruct, one new token, attention of all 28 layers, ms. Range of the medians of
2 runs (F16) and 3 runs (Q8_0; a 4th was 20-45% slower throughout and is left out):

| Cache | Tokens before | Engine | New code, head by head | New code, shared | of which values | Shared + values sampled at 0.001 |
|---|---|---|---|---|---|---|
| F16  | 5126  | 45-53   | 26-27   | 11.7-13.5 | 6-8   | 8.1-8.7 |
| F16  | 6833  | 65-70   | 45-48   | 16.1-16.8 | 9     | 10.4-11.0 |
| F16  | 30000 | 389-438 | 279-309 | 72-80     | 34-40 | 51-54 |
| Q8_0 | 5126  | 37-39   | 23-24   | 10.3-11.0 | 5     | 8.4-8.7 |
| Q8_0 | 6833  | 50-51   | 32-33   | 13.6-14.6 | 6-7   | 10.3-11.0 |
| Q8_0 | 30000 | 252-258 | 204-224 | 62-65     | 28-31 | 44-46 |

30000 is 6000 cells repeated 5 times. Earlier F16 runs gave 43-44 / 11.2 at 5126 and 63-64 / 15.6 at 6833.

- "Engine" is ggml_flash_attn_ext of the llama.cpp build. "Of which values" is shared minus the same code without values.
- Softmax does not need a second pass: like the engine, the kernel keeps a running maximum, here per block of 32 cells.
- Exact kernels differ from a double precision reference by less than 0.01% in the worst head. With Q8_0 the engine also
  rounds the query to 8 bits, which moves its worst head by 5-7%; against a reference with that rounding it is within 0.04%.

Limits: attention only, not whole tokens in the engine; one conversation; one new token at a time. Values were not recorded,
so the next layer's keys stand in for them: that does not change the time, but makes the error of the sampled variant
meaningless.
