#!/bin/bash
# what a machine that watches this branch runs at the moment: is the fork without options the original, and the long chats read as the original reads them
D=$(dirname "$0"); echo "## same"; bash $D/same.sh; echo "## reading by the original"; WAYS=normal bash $D/reading.sh
