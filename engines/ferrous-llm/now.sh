#!/bin/bash
# what a machine that watches this branch runs at the moment: the replies for the blind reading
D=$(dirname "$0"); echo "## same"; bash $D/same.sh; echo "## replies"; bash $D/replies.sh; echo "## reading"; WAYS="shared+far1024 shared+far0 shared" bash $D/reading.sh
