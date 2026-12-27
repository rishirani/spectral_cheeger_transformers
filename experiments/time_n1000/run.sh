#!/bin/sh
# Run from the top folder of the repository, on an idle machine.
set -e
PY=.venv/bin/python
[ -f weights/sct_full_c16_n100_seed0.pt ] || $PY scripts/train.py --steps 3000 --seed 0 --out weights/sct_full_c16_n100_seed0.pt
$PY scripts/eval_time.py --weights weights/sct_full_c16_n100_seed0.pt --out results/time_n1000/time_n1000.json
$PY scripts/plot_time.py --data results/time_n1000/time_n1000.json
