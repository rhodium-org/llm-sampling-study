#!/bin/sh
# Complete replies to 26 long chats with six kinds of attention, written on the CPU. Not timed. Two hours on 8 threads, most of it for reading
# the chats; with a Vulkan or CUDA build READ_NGL=99 reads them on the graphics card and it takes 50 minutes. Output: replies/*.txt
cd "$(dirname "$0")" && mkdir -p replies states && T=${LLAMA_CPP:-../llama.cpp}/build/bin/llama-attn-cut M=m15-ffn-q4_k.gguf; export N_THREADS=${N_THREADS:-8}
V="exact t7 b1 b0.25 b0.125 0.001s"    # t7: the exact attention with 7 threads, only the rounding differs
for s in long longb; do $T $M $s.txt f16 100 $V > replies/$s.txt; done
STATE=states/longc $T $M longc.txt f16 100 $V > replies/longc.txt
$T $M longd.txt f16 300 $V > replies/longd.txt
# saved chats for time_blocks.sh, so that nothing has to be read there
for k in f16 q8_0; do for c in "long 7" "long 1" "longc 1"; do set -- $c; FIRST=$2 STEP=99 STATE=states/$1 $T $M $1.txt $k 1 exact > /dev/null; done; done
