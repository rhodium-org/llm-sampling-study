#!/bin/bash
# what a machine that watches this branch runs at the moment
D=$(dirname "$0"); echo "## same"; bash "$D/same.sh"; echo "## chat"; bash "$D/chat.sh"; echo "## replies"; bash "$D/replies.sh"
echo "## attention"; target/release/ferrous-llm attnbench 1000 6000 30000
echo "## reading"; WAYS="shared+far1024+max16 shared+far4096" bash "$D/reading.sh"; WAYS=normal SETS=longc:100 FIRST=2 bash "$D/reading.sh"
