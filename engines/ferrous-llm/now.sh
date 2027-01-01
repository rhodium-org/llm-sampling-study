#!/bin/bash
# the last runs: the 16 long texts answered with a quarter of the past, after everything was read and after --read-far 4096; then a text of 120000 tokens,
# the long chats of this repository in a row as in timing.sh, read in both ways, for speed only. About 50 minutes on an RTX 2060.
D=$(dirname "$0") S=$(cd "$(dirname "$0")/../.." && pwd); echo "## reading"; REPLIES=b0.25 WAYS="shared shared+far4096+max16+words" bash "$D/reading.sh"
echo "## long text"; T=$(mktemp); cat $S/longc.txt $S/longe.txt | cut -d' ' -f2- | tr '\n' ' ' | awk '{ printf "120001"; for (i = 1; i <= 120001; ++i) printf " %s", $i; print "" }' > $T
for w in shared+far4096+max16+words shared; do FERROUS_ANY_CTX=1 target/release/ferrous-llm longchat --model $MODEL --chats $T --read $w --ways shared --max-tokens 8 2>&1 | grep -E "^(read|work read|ERROR)|panicked"; done; rm $T
