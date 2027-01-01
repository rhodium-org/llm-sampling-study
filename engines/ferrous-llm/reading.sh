#!/bin/bash
# Complete replies after 16 long chats were read in different ways. The replies themselves use the attention of the original engine, so only the reading
# differs, unless REPLIES says otherwise: REPLIES=b0.25 is --attn-blocks 0.25. normal = read as the original does, shared = everything with other rounding, the yardstick, far0 = the start and the newest tokens only,
# farN = N random tokens in between, max16 = no drawn block counts more than 16 times, words = half of them by rare words. farN+max16+words is --read-far N.
# usage, from the top of the source tree: reading.sh > reading.txt
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
for w in ${WAYS:-shared+far4096+max16+words shared+far1024+max16+words shared+far1024 shared+far1024+max16 shared+far0 shared normal}; do for x in ${SETS:-longe:120 longf:250 longc:100}; do s=${x%:*}
  $B longchat --model $M --chats $S/$s.txt --first ${FIRST:-0} --read $w --ways ${REPLIES:-normal} --max-tokens ${x#*:} --text 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | sed -u "s/^/$s $w /"
done; done
