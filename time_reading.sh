#!/bin/sh
# Reads the chat of 29983 tokens from beginning to end on a quiet machine, 4 threads: with --read-far, exactly, and exactly without the shared
# conversion (as llama.cpp itself does). About 45 minutes; a minute of rest before each. Output: reading/time_reading.txt
cd "$(dirname "$0")" && T=${LLAMA_CPP:-../llama.cpp}/build/bin/llama-attn-cut; export FIRST=1 STEP=99 READ_BATCH=256 N_THREADS=4; : > reading/time_reading.txt
one() { n=$1; shift; sleep 60; env "$@" $T m15-ffn-q4_k.gguf longc.txt f16 1 exact 2>&1 | grep -a "^read" | sed "s/^/$n: /" >> reading/time_reading.txt; }
one "far 1024" READ_FAR=1024; one "far 0" READ_FAR=0; one "everything, shared conversion" A=1; one "everything, as llama.cpp" GGML_CPU_FA_GQA=0
