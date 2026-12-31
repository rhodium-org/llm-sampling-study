#!/bin/bash
# Builds with CUDA and tests guided blocks; run from the top of the source tree. Then card_timing.sh and card_replies.sh can run.
# ARCH: 75 = Turing. MODEL: Qwen2.5-1.5B-Instruct as Q4_K_M. BENCH=1: also the attention kernels alone
B=build-cuda M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} S=$(cd "$(dirname "$0")" && pwd)
[ -f $B/build.ninja ] || cmake -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${ARCH:-75} -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_UI=OFF > $B.log 2>&1 || { tail -20 $B.log; exit 1; }
ninja -j 10 -C $B ggml-cuda ggml-cpu test-attn-blocks-cuda test-attn-read test-llama-archs llama-attn-cut > $B.log 2>&1 || { grep -E "error|Error" -A6 $B.log | head -60; exit 1; }; echo "built $(date +%T)"
if [ -n "$BENCH" ]; then
  g++ -std=c++17 -O2 -Iggml/include $S/rows_bench.cpp -L$B/bin -lggml -lggml-base -Wl,-rpath,$PWD/$B/bin -o $B/bin/rows_bench && $B/bin/rows_bench 2> /dev/null
fi
T=$B/tests/test-models-attn; mkdir -p $T; $B/bin/test-llama-archs -a "^(llama|qwen3|gemma3)$" -s 1 -o $T > $B.log 2>&1 || tail -5 $B.log
timeout 900 $B/bin/test-attn-blocks-cuda $T/*-dense.gguf 2>&1 | grep -v ggml_cuda_init | tail -60
timeout 900 $B/bin/test-attn-read $T/llama-dense.gguf $T/qwen3-dense.gguf 2>&1 | grep -v ggml_cuda_init | tail -20
