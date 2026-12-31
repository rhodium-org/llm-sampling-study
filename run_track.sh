#!/bin/bash
# Records 16 conversations (about 2 GB in track/rec), then runs the test on 4 cores. Needs about 7 GB of memory. Restartable.
set -euo pipefail; cd "$(dirname "$0")"; mkdir -p track/rec track/out; export OMP_NUM_THREADS=4
.venv/bin/python track/test_track.py
for s in long longb; do [ -e track/rec/$s.done ] || { .venv/bin/python track/record.py $s track/rec; touch track/rec/$s.done; }; done
export OMP_NUM_THREADS=1
ls track/rec/*.npz | xargs -P 4 -I{} sh -c 'o=track/out/$(basename {} .npz).json; [ -s $o ] || { .venv/bin/python track/track.py $o.tmp {} && mv $o.tmp $o; }'
for s in long longb; do echo "== $s"; .venv/bin/python track/track.py --report track/out/$s[0-9]*.json; done
echo "== all"; .venv/bin/python track/track.py --report track/out/*.json
