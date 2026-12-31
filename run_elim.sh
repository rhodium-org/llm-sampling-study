#!/bin/sh
# Output elimination in the engine, on the public passages. Timed: needs a quiet machine, about 6 minutes. Output: elim.txt
cd "$(dirname "$0")" && .venv/bin/python mktext.py && T=${LLAMA_CPP:-../llama.cpp}/build/bin/llama-output-elim; : > elim.txt
r() { m=$1; shift; printf '%s text %s ' "$m" "$1" >> elim.txt; t=$1; shift; $T qwen-$m.gguf text/$t.txt "$@" 2> /dev/null | tail -1 >> elim.txt; }
for t in 0 1 2 3 4 5; do for o in -1 100 1000 10000 100000; do r Q4_K_M $t 64 160 4 32 $o; done; done
for t in 0 1 2; do r Q4_K_M $t 32 160 4 32; r Q4_K_M $t 128 160 4 32; done
for m in Q8_0 f16; do r $m 0 64 160 4 32; done
