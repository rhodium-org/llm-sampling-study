#!/bin/bash
# What a computer without a card gains: reading 29982 tokens from beginning to end, and whole tokens after 6833 to 119932. 59966 and 119932 are the chat of
# 29983 tokens put into the memory two and four times, for speed only. Keys and values F16, one program in memory at a time. About 25 minutes.
# usage: time_processor.sh /path/to/llama-attn-cut model.gguf THREADS     main = as the main project does, all = with shared reads, the rest as in gpu/long_texts.sh
# Lines: read WAY: read 29982 tokens in S s; token N WAY: median ms of a whole token
T=$1 M=$2; export N_THREADS=$3 CUDA_VISIBLE_DEVICES= NGL=0 STEP=99 FIRST=1; cd "$(dirname "$0")" && S=$(mktemp -d) || exit 1
reading() { local n=$1; shift; sleep ${REST:-30}; env READ_BATCH=256 LLAMA_ATTN_READ_STATS=1 "$@" $T $M longc.txt f16 1 exact 2>&1 | grep -aE "^read|^ATTN_READ" | sed "s/^/read $n: /"; }
reading main GGML_CPU_FA_GQA=0
reading all STATE=$S/longc
reading word4096 READ_FAR=4096 LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0.5
reading word1024 READ_FAR=1024 LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0.5
token() { # chat, times in the memory, name, configuration, environment
  env STATE=$S/$1 REPEAT=$2 $5 $T $M $1.txt f16 25 $4 2> /dev/null | awk -v n=$3 -v e=$4 '$1 == e { print "token", $3, n ":", $4; ok = 1 } END { exit !ok }'; }
bad=0; for c in "long 1" "longc 1" "longc 2" "longc 4"; do for v in "main exact GGML_CPU_FA_GQA=0" "all exact A=1" "b1 b1 A=1" "b0.25 b0.25 A=1"; do token $c $v || bad=1; done; done
rm "$S"/longc.* "$S"/long.* && rmdir "$S"; exit $bad
