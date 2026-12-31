#!/bin/bash
# what a machine that watches this branch runs at the moment: does the final version write the replies that were judged?
D=$(dirname "$0"); T=$(mktemp -d); trap 'rm -r "$T"' EXIT; only() { grep -E "^(longb|longd) b0[.0-9]+ [0-9]+ [0-9]+ " | sed -E 's/^(\w+ b0[.0-9]+ [0-9]+ [0-9]+) [0-9.]+ /\1 /' | sort; }
echo "## same"; bash "$D/same.sh"; SETS="longb longd" bash "$D/replies.sh" | only > "$T/a"; only < "$D/results/replies.txt" > "$T/b"
wc -l < "$T/a"; cmp "$T/a" "$T/b" && echo "guided blocks: the same replies as in results/replies.txt"
