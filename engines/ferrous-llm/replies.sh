#!/bin/bash
# Complete replies to the 26 long chats of this repository, all from the same memory. normal = the attention of the original engine, shared = exact with
# other rounding, the yardstick, bX = guided blocks. usage, from the top of the source tree: replies.sh > replies.txt
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
for s in ${SETS:-long longb longc longd}; do
  n=100; [ $s = longd ] && n=300
  $B longchat --model $M --chats $S/$s.txt --read shared --ways ${WAYS:-normal,shared,b0.25,b0.125} --max-tokens $n --text 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | sed -u "s/^/$s /"
done
