#!/bin/bash
# Replies to questions about texts of 120000 and 60000 tokens (mklong120.py) on a card with 6 GB. Run from the top of the llama.cpp tree after node.sh.
# The attention, keys and values (Q8_0) of all layers are on the card; the feed-forward weights of the first layers stay with the processor.
# all = everything is read, batch = the same in batches of 256, which changes only the rounding, farN = --read-far N, limN = the same with
# no block counting more than 16 times. Every reading is answered with the
# normal attention, all and far1024 also with 25% guided blocks. What is finished stays in OUT and does not run again. The commit of the engine is
# printed, and nothing runs with a program that could not be built from it.
# "NOT AT WORK" = the log does not show that the method was used: such a run counts for nothing.
S=$(cd "$(dirname "$0")/.." && pwd) O=${OUT:-out} B=build-cuda/bin/llama-attn-cut; mkdir -p $O/texts
[ -f $O/texts/long120.json ] || LLAMA_CPP=$PWD TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-7B-Instruct-1M} ${PY:-python3} $S/mklong120.py $O/texts 2> /dev/null
ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; tail -5 build-cuda.log; exit 1; }; C0=$(git rev-parse --short HEAD); echo "== llama.cpp $C0"
export ASK=1 NGL=99 N_THREADS=${N_THREADS:-8} LLAMA_ATTN_BLOCKS_STATS=1 LLAMA_ATTN_READ_STATS=1
for i in ${TEXTS:-0 1 2 3}; do for t in ${SIZES:-t120 t60}; do for w in ${WAYS:-all far1024 batch far4096 far0 lim1024 lim4096}; do
  f=$O/${t}_$i.$w; [ -f $f.ok ] && continue
  case $w in all) V="A=1" C="exact b0.25";; batch) V="READ_BATCH=256" C=exact;; far1024) V="READ_FAR=1024" C="exact b0.25";; far*) V="READ_FAR=${w#far}" C=exact;;
    lim*) V="READ_FAR=${w#lim} LLAMA_ATTN_READ_LIMIT=16" C=exact;; esac
  a=25; [ $t = t60 ] && a=11
  for n in $a 28; do                                        # more on the processor if the card is too full
    s=$(date +%s); nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > $f.mem 2> /dev/null & m=$!
    env $V FFN_CPU=$n $B $MODEL_LONG $O/texts/${t}_$i.txt q8_0 300 $C > $f 2>&1; r=$?; kill $m; wait $m 2> /dev/null; [ $r = 0 ] && break
    echo "$t $i $w FAILED with $n layers: $(grep -aE "error|failed|no context|out of memory" $f | head -3 | tr '\n' ' ')"
  done
  [ "$(grep -acE "^(exact|b0)" $f)" = $((5 * $(echo $C | wc -w))) ] || continue
  bad=; case $w in far*) grep -qaE "^ATTN_READ [1-9]" $f || bad=1;; lim*) grep -qaE "^ATTN_READ [1-9].* up to 16 times" $f || bad=1;; esac; case "$C" in *b0*) grep -qaE "ATTN_BLOCKS read 0\.[0-4].*CUDA" $f || bad=1;; esac
  [ -z "$bad" ] && touch $f.ok || echo "$t $i $w NOT AT WORK"
  echo "$t $i $w: $(( $(date +%s) - s )) s, feed-forward of $n layers on the processor, $C0, up to $(sort -n $f.mem | tail -1) MiB, card $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  grep -aE "^read|^ATTN|^exact|^b0" $f | sed "s/^/$t $i $w /"
done; done; done
