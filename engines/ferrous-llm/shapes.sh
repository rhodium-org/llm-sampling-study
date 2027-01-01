#!/bin/bash
# Shared reads are on by default, so they must not be slower for anybody: the attention of all layers alone, the original beside shared reads, in the
# shapes of common models, in short chats and longer ones, for one new token and for 16 tokens of a prompt. Three minutes on a card that nothing else uses.
# usage, from the top of the source tree: shapes.sh > shapes.txt; without a card THREADS=4 shapes.sh, which times one layer on the processor
B=${BIN:-target/release/ferrous-llm}
while read -r name layers heads kv dim; do
  echo; echo "# $name"; LAYERS=$layers HEADS=$heads KV=$kv DIM=$dim $B attnbench ${THREADS:+--processor $THREADS} ${AT:-50 300 1000 6000} --exact 2>&1
done <<'END'
Qwen2.5-0.5B 24 14 2 64
Qwen2.5-1.5B 28 12 2 128
Qwen2.5-7B 28 28 4 128
Qwen3-0.6B 28 16 8 128
Qwen3-30B-A3B 48 32 4 128
Llama-3.1-8B 32 32 8 128
Llama-2-7B 32 32 32 128
Phi-4 40 40 10 128
LFM2-1.2B 6 16 8 64
END
