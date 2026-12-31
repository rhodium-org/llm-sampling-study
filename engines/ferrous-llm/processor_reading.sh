#!/bin/bash
# A chat of 11992 tokens read from beginning to end on a computer without a card, each way once, a minute of rest before each. A laptop slows down under
# constant load, so this shows whether what processor.sh finds for single batches, with rests, also holds for a whole text. About an hour on a laptop.
# usage, from the top of the source tree: processor_reading.sh > processor_reading.txt
S=$(cd "$(dirname "$0")/../.." && pwd) M=${MODEL:?} B=${BIN:-target/release/ferrous-llm}
for w in ${WAYS:-shared+far1024 normal original}; do sleep ${REST:-60}; echo "# $w | $(date +%T)"
  $B longchat --backend cpu --threads ${THREADS:-4} --model $M --chats $S/longe.txt --step 99 --read $w --ways normal --max-tokens 2 2>&1 | grep --line-buffered "^read"
done; echo "# end | $(date +%T)"
