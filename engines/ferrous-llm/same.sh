#!/bin/bash
# Without an option, does the fork write the same replies as the original engine, word for word? usage, from the top of the source tree:
# BASE=path/of/the/original same.sh. BASE: the program built from the tag fork-base, which is ferrous-llm v0.4.1 with the command longchat only.
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
run() { $1 longchat --model $M --chats $S/$2.txt --step $3 --max-tokens 100 ${4:-} 2> /dev/null | grep "^normal" | sed -E 's/^normal ([0-9]+) ([0-9]+) .*\|/chat \1, \2 tokens:/'; }
for x in "long 2" "longd 1"; do set -- $x; run $BASE $1 $2 > /tmp/same.a; run $B $1 $2 > /tmp/same.b
  if cmp -s /tmp/same.a /tmp/same.b; then echo "$1: $(wc -l < /tmp/same.a) replies, $(cut -d: -f2 /tmp/same.a | wc -w) tokens, all the same"; else echo "$1: DIFFERENT"; diff /tmp/same.a /tmp/same.b | cut -c1-200; fi
done; rm -f /tmp/same.a /tmp/same.b
