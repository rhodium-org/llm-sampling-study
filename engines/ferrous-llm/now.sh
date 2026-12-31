#!/bin/bash
# what a machine that watches this branch runs at the moment: the attention alone, and reading a long chat
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=target/release/ferrous-llm
card() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader; }
card; $B attnbench 1000 6000 30000 | grep -v original; card
for w in shared shared+far1024; do $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --read $w --ways shared,b0.25 --rounds 2 --max-tokens 64 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | cut -d'|' -f1-3 | cut -c1-200; done; card
