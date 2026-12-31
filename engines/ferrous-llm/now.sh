#!/bin/bash
# what a machine that watches this branch runs at the moment: do the new ways of reading work, roughly how fast
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=target/release/ferrous-llm
q() { grep --line-buffered -vE "^\[(load|mem)\]"; }
nvidia-smi --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader
timeout 300 $B longchat --model $M --chats $S/long.txt --step 4 --ways normal,shared,b1,b0.25 --max-tokens 64 --text 2>&1 | q
timeout 600 $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read shared --ways shared,b1,b0.25,b0.125 --at 1000,6000 --rounds 2 --max-tokens 64 --text 2>&1 | q
timeout 300 $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read shared+far1024 --ways shared,b0.25 --max-tokens 64 --text 2>&1 | q
