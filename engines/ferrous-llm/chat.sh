#!/bin/bash
# The program as a person uses it: a question about a long document, a second question, the conversation cleared, the first question again.
# With the original engine and with the options of the fork. usage, from the top of the source tree: BASE=path/of/the/original chat.sh > chat.txt
M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
q1="$(git show fork-base:README.md | tr '\n\r\t' '   ') Question about this document: what is this project, and what does it need to run? Answer in three sentences."
q2="Which file format does it read, and who can use it for free?"
for o in original "" "--attn-shared" "--attn-shared --attn-blocks 0.25 --read-far 1024"; do
  p=$B x=$o; if [ "$o" = original ]; then p=$BASE x=; fi
  echo; echo "# ${o:-the fork without options}"
  printf '%s\n' "$q1" "$q2" /stats /clear "$q1" /exit | $p chat --model "$M" --ctx 16384 --max-tokens 120 $x 2>&1 | grep -vE "^\[(load|mem)\]|^$" | cut -c1-700
done
