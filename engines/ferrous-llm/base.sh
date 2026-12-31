#!/bin/bash
# The engine as it was before our changes: time per token at several lengths, how much of that is attention, the time to read 30000 tokens, and whether
# the replies make sense. usage: base.sh, from the top of the source tree at the commit that only adds the command longchat (tag base)
# MODEL: Qwen2.5-1.5B-Instruct as Q4_K_M. Needs the card alone.
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:-/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf} B=${BIN:-target/release/ferrous-llm}
card() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv,noheader; }
card; $B longchat --model $M --chats $S/longc.txt --first 1 --step 9 --at 50,1000,6000,12000,20000 --attn-alone --rounds 2 --max-tokens 64 --text 2>&1 | grep -vE "^\[(load|mem)\]"; card
