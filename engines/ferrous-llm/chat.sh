#!/bin/bash
# The program as a person uses it: a question about a long document, a second question, the conversation cleared, the first question again.
# With the original engine, with the fork told to compute as the original, as it starts by itself, and with both approximations. The last line says
# whether the fork writes the words of the original when told to. usage, from the top of the source tree: BASE=path/of/the/original chat.sh > chat.txt
M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm} T=$(mktemp -d); trap 'rm -r "$T"' EXIT
document=${DOCUMENT:-$(git show fork-base:README.md)}
q1="$(tr '\n\r\t' '   ' <<< "$document") Question about this document: what is this project, and what does it need to run? Answer in three sentences."
q2="Which file format does it read, and who can use it for free?"
for o in original --no-attn-shared "" "--attn-blocks 0.25 --read-far 1024"; do
  p=$B x=$o; if [ "$o" = original ]; then p=$BASE x=; fi
  echo; echo "# ${o:-the fork without options}"
  printf '%s\n' "$q1" "$q2" /stats /clear "$q1" /exit | $p chat --model "$M" --ctx 16384 --max-tokens 120 $x $MORE 2>&1 | grep -vE "^\[(load|mem)\]|^$" > "$T/all"
  cut -c1-700 "$T/all"
  # the replies alone: from "AI>" to the line with the speed
  awk '/^AI> /{p=1} /^\[[0-9.]+ T\/s/{p=0} p' "$T/all" > "$T/reply ${o%% *}"
done
echo; w=$(wc -w < "$T/reply original")
if [ "$w" -gt 0 ] && cmp -s "$T/reply original" "$T/reply --no-attn-shared"; then echo "original and --no-attn-shared: $w words, all the same"; else echo "original and --no-attn-shared: DIFFERENT"; diff "$T/reply original" "$T/reply --no-attn-shared"; fi
