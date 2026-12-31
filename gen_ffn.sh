#!/bin/sh
mkdir -p gen15
for c in "$@"; do t=${c%%:*}; s=${c##*:}; ../llama.cpp/build/bin/llama-ffn-coarse m15-ffn-$t.gguf tokgen.txt $s 4 0 120 > gen15/$t.$s.tmp 2> gen15/$t.$s.err && mv gen15/$t.$s.tmp gen15/$t.$s; done
