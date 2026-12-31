#!/bin/bash
# the last runs: chats that are still missing in results/reading.txt, one of them once more to see whether another card writes the same
D=$(dirname "$0"); echo "## same"; bash "$D/same.sh"; echo "## reading"
WAYS=shared+far4096 SETS=longf:250 bash "$D/reading.sh"; WAYS=shared+far4096 SETS=longc:100 bash "$D/reading.sh"; WAYS=normal SETS=longc:100 FIRST=3 bash "$D/reading.sh"
