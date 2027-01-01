#!/bin/bash
# The engine reads a prompt in batches of 16 tokens, and most of their time is not attention. Do larger ones read faster, and is the reply still sensible?
# One chat of 15970 tokens. usage, from the top of the source tree: batches.sh > batches.txt
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
for b in ${BATCHES:-16 32 64 128}; do for w in normal shared shared+far4096+max16+words; do if [ $w = normal ] && [ $b != 16 ] && [ $b != 64 ]; then continue; fi
  $B longchat --model $M --chats $S/longe.txt --first 1 --step 99 --max-batch $b --read $w --ways shared --max-tokens 60 --text 2>&1 | grep -vE "^\[(load|mem|attn)\]" | sed "s/^/batch $b /" | cut -c1-600
done; done
