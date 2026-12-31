#!/bin/sh
{ for a in topk uniform importance hadamard; do for f in .1 .2 .3 .5 .7 .9; do echo "$a $f"; done; done; } |
 xargs -P 4 -L 1 sh -c 'timeout 400 .venv/bin/python layers.py $0 $1 > log_l_$0_$1 2>&1 || echo "FAILED $0 $1"'
