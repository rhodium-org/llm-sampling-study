#!/bin/bash
# the last runs: with shared reads on by default, does the fork still write the words of the original when told to, what does a person see, is anybody
# slower; then --read-far with rare words on all 16 long chats, and what is still missing in results/reading.txt; then whether larger batches read faster
D=$(dirname "$0") S=$(cd "$(dirname "$0")/../.." && pwd); echo "## same"; bash "$D/same.sh"; echo "## chat"; bash "$D/chat.sh"; echo "## shapes"; bash "$D/shapes.sh"
echo "## short chats"; target/release/ferrous-llm longchat --model $MODEL --chats $S/long.txt --step 99 --read shared --ways normal,shared --at 20,50,100,200,400 --rounds 5 --max-tokens 64 2>&1 | grep "^at "
echo "## reading"; WAYS="shared+far4096+max16+words shared+far1024+max16+words" bash "$D/reading.sh"; WAYS=normal SETS=longc:100 FIRST=3 bash "$D/reading.sh"
echo "## the same chat on two cards"; WAYS=shared+far1024 SETS=longe:120 FIRST=7 bash "$D/reading.sh"
echo "## batches"; BATCHES="16 32 64 128" bash "$D/batches.sh"
