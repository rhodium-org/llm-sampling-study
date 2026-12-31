#!/bin/sh
# Part 1 again on public text: sampling inside the layers, choosing the output token, the critical response. About 25 minutes.
cd "$(dirname "$0")" && P=.venv/bin/python; $P test_common.py && $P capture.py && ./run_output.sh && ./run_layers.sh && $P tree_out.py > tree_out.txt &&
seq 0 3 | xargs -P 4 -I{} $P rc_cut.py {} && seq 0 3 | xargs -P 4 -I{} $P rc_graded.py {} && $P rc_report.py > rc_report.txt
