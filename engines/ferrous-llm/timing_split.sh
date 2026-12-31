#!/bin/bash
# A model that does not fit onto the card: Qwen2.5-7B-Instruct-1M as Q4_K_M, about 4.7 GB, on a card with 6 GB. Some layers stay with the processor.
# usage, from the top of the source tree: BASE=path/of/the/original MODEL_LONG=model.gguf timing_split.sh > timing_split.txt. About 20 minutes.
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL_LONG:?} B=${BIN:-target/release/ferrous-llm}
say() { sleep 20; echo; echo "# $1 | $(date +%T) | $(nvidia-smi --query-gpu=name,temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader)"; }
lines() { grep --line-buffered -vE "^\[mem\]" | sed -u -E 's/^(([^|]*\|){5}[^|]*)\|.*/\1/; s/\|( [0-9]+){12,}.*//'; }
X="--model $M --chats $S/longe.txt --step 99 --at 1000,6000 --rounds 2 --max-tokens 24"
say "the original engine, a chat of 11992 tokens"; $BASE longchat $X 2>&1 | lines
say "the ways in turns"; $B longchat $X --read shared+far1024 --ways normal,shared,shared+b0.25 --text 2>&1 | lines
say "end"
