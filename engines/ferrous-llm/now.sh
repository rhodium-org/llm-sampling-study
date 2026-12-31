#!/bin/bash
# what a machine that watches this branch runs at the moment
D=$(dirname "$0"); echo "## chat"; bash "$D/chat.sh"; echo "## timing"; bash "$D/timing.sh"; echo "## reading"; WAYS="shared+far1024+max16 shared+far4096" bash "$D/reading.sh"
