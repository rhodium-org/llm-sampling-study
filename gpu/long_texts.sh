#!/bin/bash
# Questions about texts of 120000 and 60000 tokens (mklong120.py) on a card with 6 GB. Every call does one run: the first line of long_runs.txt that
# has no result yet, so the list can change while it is worked off. Exit code 3: nothing left. Run from the top of the llama.cpp tree after node.sh.
# Lines: SIZE TEXT WAY WHAT, e.g. t120 0 lim1024 follow,exact
# WAY    how the text is read: all; batch = all in batches of 256, which changes only the rounding; farN = --read-far N; limN = the same and no block
#        counts more than 16 times; wordN = like limN, half of the far blocks chosen by the rare words they share with the batch; with _A-B at the end, e.g. far0_7-13, layers A to B look at everything
# WHAT   who answers: exact = the normal attention, b0.25 = guided blocks; follow = how well the reply after reading all is still predicted
# The attention, keys and values (Q8_0) of all layers are on the card; the feed-forward weights of the first layers stay with the processor.
# Results: OUT, printed as SIZE TEXT WAY ..., and what is in long/replies.txt already does not run again. The commit of the engine is printed, and nothing
# runs with a program that could not be built from it. NOT AT WORK = the log does not show that the method was used: such a run counts for nothing.
S=$(cd "$(dirname "$0")/.." && pwd) O=${OUT:-out} B=build-cuda/bin/llama-attn-cut K=long/replies.txt; mkdir -p $O/texts
[ -f $O/texts/long120.json ] || LLAMA_CPP=$PWD TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-7B-Instruct-1M} ${PY:-python3} $S/mklong120.py $O/texts 2> /dev/null
has() { cat $S/$K $O/replies.txt 2> /dev/null | grep -aE "^$1 $2 $3 $4 [0-9]" | sort -u | wc -l; }        # results of a way and an answerer
while read -r t i w what _; do
  case $t in t120|t60) ;; *) continue;; esac
  f=$O/${t}_$i.$w.$what; [ -f $f.ok ] || [ -f $f.bad ] && continue
  C=$(echo ",$what," | sed 's/,follow,/,/; s/^,//; s/,$//; s/,/ /g'); done=1; for c in $C; do [ $(has $t $i $w $c) -ge 5 ] || done=; done
  case ",$what," in *,follow,*) [ $(has $t $i $w "follow exact") -ge 5 ] || done=;; esac
  [ -n "$done" ] && continue
  ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; tail -5 build-cuda.log; exit 1; }
  z=${w%%_*}; case $z in all) V="A=1";; batch) V="READ_BATCH=256";; far*) V="READ_FAR=${z#far} LLAMA_ATTN_READ_LIMIT=0 LLAMA_ATTN_READ_WORDS=0";; lim*) V="READ_FAR=${z#lim} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0";;
    word*) V="READ_FAR=${z#word} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0.5";; *) echo "$w?"; touch $f.bad; continue;; esac
  case $w in *_*) V="$V LLAMA_ATTN_READ_FULL=${w#*_}";; esac
  case ",$what," in *,follow,*) cat $S/$K $O/replies.txt 2> /dev/null | grep -aE "^$t $i all exact " | cut -d' ' -f4- > $f.follow; V="$V FOLLOW=$f.follow"; [ -n "$C" ] || V="$V FOLLOW_ONLY=1";; esac
  a=25; [ $t = t60 ] && a=11; export ASK=1 NGL=99 N_THREADS=${N_THREADS:-8} LLAMA_ATTN_BLOCKS_STATS=1 LLAMA_ATTN_READ_STATS=1; ok=
  for n in $a 28; do                                        # more on the processor if the card is too full
    s=$(date +%s); nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 5 > $f.mem 2> /dev/null & m=$!
    env $V FFN_CPU=$n $B $MODEL_LONG $O/texts/${t}_$i.txt q8_0 300 ${C:-exact} > $f 2>&1; r=$?; kill $m; wait $m 2> /dev/null; [ $r = 0 ] && { ok=1; break; }
    echo "$t $i $w $what FAILED with $n layers: $(grep -aE "error|failed|no context|no reply|out of memory" $f | head -3 | tr '\n' ' ')"
  done
  case $w in far*) grep -qaE "^ATTN_READ [1-9]" $f || ok=;; lim*) grep -qaE "^ATTN_READ [1-9].* up to 16 times" $f || ok=;; word*) grep -qaE "^ATTN_READ [1-9].* [1-9][0-9]* blocks by words" $f || ok=;; esac
  case $w in *_*) grep -qaE "^ATTN_READ [1-9].* [1-9][0-9]* layers in full" $f || ok=;; esac
  case "$C" in *b0*) grep -qaE "ATTN_BLOCKS read 0\.[0-4].*CUDA" $f || ok=;; esac
  [ -n "$ok" ] && touch $f.ok || { touch $f.bad; echo "$t $i $w $what NOT AT WORK"; }
  echo "$t $i $w $what: $(( $(date +%s) - s )) s, feed-forward of $n layers on the processor, llama.cpp $(git rev-parse --short HEAD), up to $(sort -n $f.mem | tail -1) MiB, card $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  [ -n "$ok" ] && grep -aE "^read|^ATTN|^exact|^b0|^follow" $f | sed "s/^/$t $i $w /" | tee -a $O/replies.txt
  exit 0
done < $S/gpu/long_runs.txt
exit 3
