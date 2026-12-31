#!/bin/sh
P=.venv/bin/python
$P gen.py prompts.json rep_res3bit.json 3 top:2:.25 > lg1 2>&1 &
$P gen.py prompts.json rep_plain3bit.json 3 top:3:0 > lg2 2>&1 &
$P gen.py prompts.json rep_gate70.json 3 gate .7 > lg3 2>&1 &
wait
$P ../llama.cpp/convert_hf_to_gguf.py model-it --outtype f16 --outfile it-f16.gguf > lg4 2>&1
../llama.cpp/build/bin/llama-quantize it-f16.gguf it-Q4_K_M.gguf Q4_K_M > lg5 2>&1
$P gen_llama.py rep_q4.json it-Q4_K_M.gguf 0
$P gen_llama.py rep_elim64.json it-f16.gguf 64
echo done
