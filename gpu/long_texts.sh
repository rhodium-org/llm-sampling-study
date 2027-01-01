#!/bin/bash
# Questions about texts of 120000 and 60000 tokens (mklong120.py) on a card with 6 GB. Every call does one run: the first line of long_runs.txt that
# has no result yet, so the list can change while it is worked off. Exit code 3: nothing left. Run from the top of the llama.cpp tree after node.sh.
# Lines: SIZE TEXT WAY WHAT, e.g. t120 0 lim1024 follow,exact
# WAY    how the text is read: all; batch = all in batches of 256, which changes only the rounding; farN = --read-far N; limN = the same and no block
#        counts more than 16 times; wordN = like limN, half of the far blocks chosen by the rare words they share with the batch; with _A-B at the end, e.g. far0_7-13, layers A to B look at everything
# WHAT   who answers: exact = the normal attention, b0.25 = guided blocks, b0.25w = and the blocks that hold the newest words of the chat (only the engine at 04d3a03 can do that); follow = how well the reply after reading all is still predicted
# Or: t30 chats WAY replies = the 16 chats of 12000 to 30000 tokens (longe, longf, longc) with the 1.5B model, see read_replies.sh; blocks instead of
# replies = answered with 25% guided blocks
# Or: speed 120 WAY ROUND = how long it takes to read the first 120000 tokens of text 1 with the 1.5B model, all of it on the card, keys and values F16
# Or: processor ROUND = the same and whole tokens without the card, on the processor of this computer, see time_processor.sh
# The attention, keys and values (Q8_0) of all layers are on the card; the feed-forward weights of the first layers stay with the processor.
# Results: OUT, printed as SIZE TEXT WAY ..., and what is in long/replies.txt already does not run again. The commit of the engine is printed, and nothing
# runs with a program that could not be built from it. NOT AT WORK = the log does not show that the method was used: such a run counts for nothing.
S=$(cd "$(dirname "$0")/.." && pwd) O=${OUT:-out} B=build-cuda/bin/llama-attn-cut K=long/replies.txt; mkdir -p $O/texts
same() { [ -f $O/texts/$1_$2.txt ] && grep -q "^$1 $2 .* $(sha256sum < $O/texts/$1_$2.txt | cut -c1-16)$" $S/long/texts.txt; }      # is a text the one in the list of checksums?
for t in t120 t60; do for i in 0 1 2 3 4 5 6; do same $t $i || { LLAMA_CPP=$PWD TOKENIZER=${TOKENIZER:-Qwen/Qwen2.5-7B-Instruct-1M} ${PY:-python3} $S/mklong120.py $O/texts 2> /dev/null; break 2; }; done; done
has() { cat $S/$K $O/replies.txt 2> /dev/null | grep -aE "^$1 $2 $3 $4 [0-9]" | sort -u | wc -l; }        # results of a way and an answerer
model15() {                                                 # the 1.5B model, as Q
  Q=/w/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf; [ -f $Q ] || $(dirname $PY)/hf download Qwen/Qwen2.5-1.5B-Instruct-GGUF $(basename $Q) --revision 91cad51170dc346986eccefdc2dd33a9da36ead9 --local-dir $(dirname $Q) > /dev/null 2>&1
  echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  $Q" | sha256sum -c --quiet
}
way() {                                                     # the environment for a way of reading, as V
  local z=${1%%_*}
  case $z in all) V="A=1";; batch) V="READ_BATCH=256";; far*) V="READ_FAR=${z#far} LLAMA_ATTN_READ_LIMIT=0 LLAMA_ATTN_READ_WORDS=0";; lim*) V="READ_FAR=${z#lim} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0";;
    word*) V="READ_FAR=${z#word} LLAMA_ATTN_READ_LIMIT=16 LLAMA_ATTN_READ_WORDS=0.5";; *) echo "$1?"; return 1;; esac
  case $1 in *_*) V="$V LLAMA_ATTN_READ_FULL=${1#*_}";; esac
}
while read -r t i w what _; do
  if [ "$t" = t30 ]; then
    c=exact; [ "$what" = blocks ] && c=b0.25; f=$O/t30.$w.$c; [ -f $f.ok ] || [ -f $f.bad ] && continue
    [ $(cat $S/$K $O/replies.txt 2> /dev/null | grep -aE "^t30 long[efc] $w $c [0-9]" | sort -u | wc -l) -ge 16 ] && continue
    model15 || { echo "t30 $w: no model"; touch $f.bad; exit 0; }
    ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; exit 1; }
    s=$(date +%s); WAYS=$w ANSWERS=$c MODEL=$Q bash $S/gpu/read_replies.sh $S longe:120 longf:250 longc:100 > $f 2>&1; n=$(grep -cE " $w $c " $f)
    [ $c = exact ] || [ $(grep -cE "ATTN_BLOCKS read 0\.[0-4].*CUDA" $f) = 3 ] || { echo "t30 $w $c NOT AT WORK"; n=0; }
    [ $n = 16 ] && touch $f.ok || { touch $f.bad; echo "t30 $w $c FAILED: $n of 16 replies"; }
    echo "t30 chats $w $what: $(( $(date +%s) - s )) s, llama.cpp $(git rev-parse --short HEAD)"; sed "s/^/t30 /" $f | tee -a $O/replies.txt; exit 0
  fi
  if [ "$t" = speed ]; then
    f=$O/speed.$i.$w.$what; [ -f $f.ok ] || [ -f $f.bad ] && continue
    grep -qaE "^speed $i $w $what read " $S/$K && continue
    way $w || { touch $f.bad; continue; }; model15 || { echo "speed: no model"; touch $f.bad; exit 0; }
    ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; exit 1; }
    awk -v n=${i}000 'NR == 1 { if (n > $1) n = $1; printf "%d", n; for (k = 2; k <= n + 1; ++k) printf " %s", $k; print "" }' $O/texts/t120_1.txt > $f.txt
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    env $V NGL=99 N_THREADS=8 LLAMA_ATTN_READ_STATS=1 $B $Q $f.txt f16 1 exact > $f 2>&1; r=$?
    { grep -aE "^read|^ATTN_READ" $f; echo "run with $u MiB of the card in use before, exit $r, llama.cpp $(git rev-parse --short HEAD), card $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"; } | sed "s/^/speed $i $w $what /" | tee -a $O/replies.txt
    [ $r = 0 ] && touch $f.ok || touch $f.bad; exit 0
  fi
  if [ "$t" = processor ]; then
    f=$O/processor.$i; [ -f $f.ok ] || [ -f $f.bad ] && continue
    grep -qaE "^processor $i run " $S/$K && continue
    model15 || { echo "processor: no model"; touch $f.bad; exit 0; }
    ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; exit 1; }
    s=$(date +%s); TMPDIR=$O bash $S/time_processor.sh $PWD/$B $Q 8 > $f 2>&1; r=$?
    { grep -aE "^read|^token" $f; echo "run $(( $(date +%s) - s )) s, exit $r, $(lscpu | sed -n 's/^Model name: *//p'), 8 threads, llama.cpp $(git rev-parse --short HEAD)"; } | sed "s/^/processor $i /" | tee -a $O/replies.txt
    [ $r = 0 ] && touch $f.ok || touch $f.bad; exit 0
  fi
  case $t in t120|t60) ;; *) continue;; esac
  same $t $i || { echo "$t $i: ANOTHER TEXT than in long/texts.txt"; continue; }
  f=$O/${t}_$i.$w.$what; [ -f $f.ok ] || [ -f $f.bad ] && continue
  C=$(echo ",$what," | sed 's/,follow,/,/; s/^,//; s/,$//; s/,/ /g'); done=1; for c in $C; do [ $(has $t $i $w $c) -ge 5 ] || done=; done
  case ",$what," in *,follow,*) [ $(has $t $i $w "follow exact") -ge 5 ] || done=;; esac
  [ -n "$done" ] && continue
  ninja -j 10 -C build-cuda llama-attn-cut > build-cuda.log 2>&1 || { echo "BUILD FAILED"; tail -5 build-cuda.log; exit 1; }
  way $w || { touch $f.bad; continue; }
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
  case "$C" in *b0.*w*) grep -qaE "ATTN_BLOCKS read .* 0\.0*[1-9][0-9]* because of words" $f || ok=;; esac
  [ -n "$ok" ] && touch $f.ok || { touch $f.bad; echo "$t $i $w $what NOT AT WORK"; }
  echo "$t $i $w $what: $(( $(date +%s) - s )) s, feed-forward of $n layers on the processor, llama.cpp $(git rev-parse --short HEAD), up to $(sort -n $f.mem | tail -1) MiB, card $(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader)"
  [ -n "$ok" ] && grep -aE "^read|^ATTN|^exact|^b0|^follow" $f | sed "s/^/$t $i $w /" | tee -a $O/replies.txt
  exit 0
done < $S/gpu/long_runs.txt
exit 3
