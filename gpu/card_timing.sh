#!/bin/bash
# Whole tokens with everything on the card, 6000 tokens before, and 30000 once, twice and four times. The model was trained for 32768: beyond
# that it is for speed only. Needs the card alone; 20 s of rest before every run so that it does not have to slow down for heat. 15 minutes.
# Run from the top of the llama.cpp tree after node.sh. Output: memory type, tokens before, round: configuration ms ... | temperature, clock
B=build-cuda M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} S=$(dirname "$0")
export NGL=99 STEP=1000
awk '{ printf "6000"; for (i = 2; i <= 6001; ++i) printf " %s", $i; print "" }' $S/tokens.txt > $B/short.txt
for r in 1 2; do for k in f16 q8_0; do for c in "short 1" "state 1" "state 2" "state 4"; do set -- $c
  F=$S/tokens.txt; [ $1 = short ] && F=$B/short.txt; sleep 20
  STATE=$B/$1 REPEAT=$2 $B/bin/llama-attn-cut $M $F $k 64 exact b0.25 b0.125 exact 2> /dev/null |
    awk -v k=$k -v r=$r '{ printf "%s %s %s", (NR==1 ? k " " $3 " round " r ":" : ""), $1, $4 }'
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | sed 's/^/ | /'
done; done; done
# what the processor needs of that for choosing
for x in "1 b0.25" "4 b0.25" "4 b0.125"; do set -- $x
  STATE=$B/state REPEAT=$1 LLAMA_ATTN_BLOCKS_STATS=1 $B/bin/llama-attn-cut $M $S/tokens.txt f16 64 $2 2>&1 | grep ATTN | sed "s/^/$1 times, $2: /"
done
