#!/bin/bash
# what a machine that watches this branch runs at the moment
D=$(dirname "$0"); echo "## chat"; bash "$D/chat.sh"; echo "## reading"; WAYS=normal bash "$D/reading.sh"
