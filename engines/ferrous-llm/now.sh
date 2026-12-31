#!/bin/bash
# what a machine that watches this branch runs at the moment: the attention alone, several times because others use the card too
B=target/release/ferrous-llm
card() { nvidia-smi --query-gpu=temperature.gpu,clocks.sm,utilization.gpu,memory.used --format=csv,noheader; }
for i in 1 2 3; do card; $B attnbench 1000 6000 30000 | grep -v original; done; card
