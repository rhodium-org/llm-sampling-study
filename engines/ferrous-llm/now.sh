#!/bin/bash
# what a machine that watches this branch runs at the moment: a chat of 2700 tokens with the model on the processor
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=target/release/ferrous-llm
card() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader; }
card
for v in 0 1; do echo "FERROUS_ATTN_SHARED=$v"; FERROUS_ATTN_SHARED=$v timeout 400 $B longchat --cpu-only --threads 6 --model $M --chats $S/longd.txt --first 1 --step 9 --ways normal,b0.25 --rounds 2 --max-tokens 48 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | cut -c1-330; done; card
