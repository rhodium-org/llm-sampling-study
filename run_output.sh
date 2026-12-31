#!/bin/sh
# independent parts, each saved on its own; at most 4 at once (4 physical cores)
{ for a in importance hadamard uniform; do for s in search0 search1 search2 search3 response; do echo "$a $s"; done; done; for i in 0 1 2 3 4 5 6 7; do echo "importance halving$i"; done; } |
 xargs -P 4 -L 1 sh -c 'timeout 400 .venv/bin/python output_layer.py $0 $1 > log_$0_$1 2>&1 || echo "FAILED $0 $1"'
