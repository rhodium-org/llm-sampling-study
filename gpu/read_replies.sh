#!/bin/bash
# Complete replies after reading long chats in different ways; the replies themselves use the normal attention, so only reading differs.
# usage: read_replies.sh folder-with-chats set:tokens...     run from the top of the llama.cpp tree after node.sh
# all = everything is read, batch = the same in batches of 256, which changes only the rounding, farN = --read-far N
D=$1; shift; export NGL=99 M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf}
for x in "$@"; do s=${x%%:*}; for w in all batch far0 far1024 far4096; do
  case $w in all) V="A=1";; batch) V="READ_BATCH=256";; far*) V="READ_FAR=${w#far}";; esac
  env $V build-cuda/bin/llama-attn-cut $M $D/$s.txt f16 ${x##*:} exact 2>&1 | grep -aE "^read|^exact" | sed "s/^/$s $w /"
done; done
