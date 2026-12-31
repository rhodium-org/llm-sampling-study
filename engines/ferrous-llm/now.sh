#!/bin/bash
# what a machine that watches this branch runs at the moment: the replies for the blind reading
D=$(dirname "$0"); echo "## replies"; bash $D/replies.sh; echo "## reading"; bash $D/reading.sh
