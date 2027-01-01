#!/bin/bash
# Times on a card that nothing else uses, about 45 minutes. usage, from the top of the source tree: BASE=path/of/the/original timing.sh > timing.txt
# BASE: the program built from the tag fork-base, which is ferrous-llm v0.4.1 with the command longchat and nothing else.
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
say() { sleep 20; echo; echo "# $1 | $(date +%T) | $(nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv,noheader)"; }
lines() { grep --line-buffered -vE "^\[(load|mem)\]" | sed -u -E 's/^(([^|]*\|){3}[^|]*)\|.*/\1/; s/\|( [0-9]+){12,}.*//'; }
say "the attention alone: median, tenth percentile, smallest, ms for all 28 layers"
$B attnbench 1000 6000 30000 60000 120000
say "the original engine: a chat of 29983 tokens"
$BASE longchat --model $M --chats $S/longc.txt --first 1 --step 9 --at 50,1000,6000,12000,20000 --attn-alone --rounds 2 --max-tokens 48 2>&1 | lines
say "whole tokens and batches of a prompt, the ways in turns, three rounds"
$B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read shared --ways normal,shared,b1,b0.25,b0.125,shared+far1024 --at 50,1000,6000,12000,20000 --rounds 3 --batches 3 --max-tokens 48 2>&1 | lines
for w in shared+far1024 shared+far0; do
  say "reading the same chat: $w"; $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read $w --ways shared --max-tokens 8 2>&1 | lines
done
say "longer than the model was trained for, for speed only: the long chats of this repository in a row"
T=$(mktemp); cat $S/longc.txt $S/longe.txt | cut -d' ' -f2- | tr '\n' ' ' | awk '{ printf "120001"; for (i = 1; i <= 120001; ++i) printf " %s", $i; print "" }' > $T
FERROUS_ANY_CTX=1 $B longchat --model $M --chats $T --read shared+far1024 --at 60000 --ways normal,shared,b0.25,b0.125 --rounds 2 --max-tokens 24 2>&1 | lines
say "the same text read with --read-far 4096 and with shared reads, for results/reading_120000.txt"
for w in shared+far4096+max16+words shared; do FERROUS_ANY_CTX=1 $B longchat --model $M --chats $T --read $w --ways shared --max-tokens 8 2>&1 | lines; done; rm $T
say "short chats, for results/short_chats_rtx2060.txt"
$B longchat --model $M --chats $S/long.txt --step 99 --read shared --ways normal,shared --at 20,50,100,200,400 --rounds 5 --max-tokens 64 2>&1 | grep "^at "
say "end"
