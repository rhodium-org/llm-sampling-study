#!/bin/sh
# usage: time_blocks.sh ROUND   whole tokens at 5126 to 120000 cells; quiet machine, one configuration in memory at a time.
# 60000 and 120000 are the 30000-token conversation 2 and 4 times: right for speed, meaningless as text (the model was trained for 32768)
cd "$(dirname "$0")" && mkdir -p attn states; T=${LLAMA_CPP:-../llama.cpp}/build/bin/llama-attn-cut; O=attn/time_blocks.$1; : > $O
one() { # name, kv type, tokens file, conversation, repeat, config
  n=$1; export FIRST=$4 STEP=99 REPEAT=$5 STATE=states/$(basename $3 .txt); [ "$n" = main ] && export GGML_CPU_FA_GQA=0 || export GGML_CPU_FA_GQA=1
  $T m15-ffn-q4_k.gguf $3 $2 25 $6 2> /dev/null | awk -v n=$n -v k=$2 '{print k, $3, n, $4}' >> $O; }
for k in f16 q8_0; do
  for c in "long.txt 7 1" "long.txt 1 1" "longc.txt 1 1" "longc.txt 1 2" "longc.txt 1 4"; do set -- $c
    V="main:exact shared:exact b1:b1 b0.25:b0.25"; [ $1 = long.txt ] && V="$V b0.125:b0.125 cut:0.001s"
    for v in $V; do one ${v%%:*} $k $1 $2 $3 ${v#*:}; done; done; done
