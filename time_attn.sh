#!/bin/sh
# usage: time_attn.sh ROUND KVTYPE config...   25 tokens per conversation, conversations 1, 4 and 7
r=$1; k=$2; shift 2; mkdir -p attn; FIRST=1 STEP=3 N_THREADS_BATCH=8 ../llama.cpp/build/bin/llama-attn-cut m15-ffn-q4_k.gguf long.txt $k 25 "$@" > attn/time.$k.$r 2> /dev/null
awk -v k=$k '{print k, $1, "conv", $2, "cells", $3, "ms", $4}' attn/time.$k.$r
