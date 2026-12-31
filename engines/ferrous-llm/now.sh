#!/bin/bash
# what a machine that watches this branch runs at the moment: the attention alone, and whole tokens of one long chat
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=target/release/ferrous-llm
card() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader; }
card; $B attnbench 1000 6000 30000; card; $B attnbench 1000 6000 30000; card
timeout 600 $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read shared --ways shared,b1,b0.25,b0.125 --at 1000,6000 --rounds 3 --max-tokens 64 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | cut -d'|' -f1-3 | cut -c1-200; card
