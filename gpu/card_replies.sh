#!/bin/bash
# Complete replies to the 26 long chats, read and written on the card. usage: card_replies.sh folder with long.txt longb.txt longc.txt longd.txt
# Run from the top of the llama.cpp tree after node.sh. noflash = the yardstick: the exact attention with other rounding. 5 minutes
export NGL=99
for s in long longb longc longd; do
  echo "== $s"; n=100; [ $s = longd ] && n=300
  build-cuda/bin/llama-attn-cut ${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} $1/$s.txt f16 $n exact noflash b1 b0.25 b0.125 2> /dev/null
done
