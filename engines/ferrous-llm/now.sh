#!/bin/bash
# the last runs: with shared reads on by default, does the fork still write the words of the original when told to, what does a person see, is anybody
# slower; then the chats that are still missing in results/reading.txt, one of them once more to see whether another card writes the same
D=$(dirname "$0") S=$(cd "$(dirname "$0")/../.." && pwd); echo "## same"; bash "$D/same.sh"; echo "## chat"; bash "$D/chat.sh"; echo "## shapes"; bash "$D/shapes.sh"
echo "## short chats"; target/release/ferrous-llm longchat --model $MODEL --chats $S/long.txt --step 99 --read shared --ways normal,shared --at 20,50,100,200,400 --rounds 5 --max-tokens 64 2>&1 | grep "^at "
echo "## reading"
WAYS=shared+far4096 SETS=longf:250 bash "$D/reading.sh"; WAYS=shared+far4096 SETS=longc:100 bash "$D/reading.sh"; WAYS=normal SETS=longc:100 FIRST=3 bash "$D/reading.sh"
