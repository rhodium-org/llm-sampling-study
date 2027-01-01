#!/bin/bash
# Complete replies after reading long chats in different ways; the replies themselves use the normal attention, so only reading differs.
# usage: read_replies.sh folder-with-chats set:tokens...     run from the top of the llama.cpp tree after node.sh; env WAYS, MODEL
# ANSWERS=b0.25: the replies use 25% guided blocks instead
# all = everything is read, batch = the same in batches of 256, which changes only the rounding, farN = N far tokens at random with their full weight,
# limN = the same and no block counts more than 16 times, wordN = like limN, half of the far blocks chosen by the rare words they share with the batch
D=$1; shift; export NGL=99 LLAMA_ATTN_READ_STATS=1 LLAMA_ATTN_BLOCKS_STATS=1 M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf}
for x in "$@"; do s=${x%%:*}; for w in ${WAYS:-all batch far0 far1024 far4096}; do
  R="LLAMA_ATTN_READ_LIMIT=0 LLAMA_ATTN_READ_WORDS=0"
  case $w in all) V="A=1";; batch) V="READ_BATCH=256";; far*) V="READ_FAR=${w#far} $R";; lim*) V="READ_FAR=${w#lim} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0";;
    word*) V="READ_FAR=${w#word} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0.5";; esac
  env $V build-cuda/bin/llama-attn-cut $M $D/$s.txt f16 ${x##*:} ${ANSWERS:-exact} 2>&1 | grep -aE "^read|^exact|^b0|^ATTN" | sed "s/^/$s $w /"
done; done
