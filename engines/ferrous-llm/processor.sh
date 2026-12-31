#!/bin/bash
# Whole tokens and the reading of a long text on a computer without a card. Reads one chat of 29983 tokens once and stops at several lengths, where the
# ways take turns, three rounds, with a rest before each because a laptop slows down when it is hot. About an hour and a half on a laptop.
# usage, from the top of the source tree: processor.sh > processor.txt. original = the loops of the original engine, normal = shared reads, the same bits.
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:?} B=${BIN:-target/release/ferrous-llm}
hot() { cat /sys/class/thermal/thermal_zone*/temp 2> /dev/null | sort -n | tail -1; }
echo "# whole tokens and batches | $(date +%T) | $(lscpu | sed -n 's/^Model name: *//p'), ${THREADS:-4} threads | $(hot)"
$B longchat --backend cpu --threads ${THREADS:-4} --model $M --chats $S/longc.txt --first 1 --step 9 --read shared+far1024 --ways original,normal,b0.25,b0.125,shared+far1024 \
  --at ${AT:-50,1000,6000,12000,20000} --rounds ${ROUNDS:-3} --rest ${REST:-10} --batches 3 --max-tokens ${TOKENS:-16} 2>&1 | grep --line-buffered -vE "^\[(load|mem)\]" | sed -u -E 's/^(([^|]*\|){5}[^|]*)\|.*/\1/; s/\|( [0-9]+){12,}.*//'
echo "# end | $(date +%T) | $(hot)"
