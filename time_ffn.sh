#!/bin/sh
# usage: time_ffn.sh A|B config...   config = format:share
r=$1; shift; mkdir -p ffn
for c in "$@"; do t=${c%%:*}; s=${c##*:}
 ../llama.cpp/build/bin/llama-ffn-coarse m15-ffn-$t.gguf tok$r.txt $s 4 > ffn/$t.$s.$r 2> ffn/$t.$s.$r.err; echo "$r $t $(grep TIME ffn/$t.$s.$r.err)"; done
