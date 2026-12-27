#!/bin/sh
# Run from the top folder of the repository. Needs the weights from experiments/attention_forms.
set -e
PY=.venv/bin/python
for s in 1 2; do
  $PY scripts/eval_search.py --jobs 3 --weights weights/sct_shared_c16_n100_seed0.pt --graphs 10 --seed $s --out results/control/control_seed$s.json \
    --searches "diverse beam 64" "control: single-node moves" "control: no improvement" \
    "METIS, refine all" "METIS" "multistart, refine all" "multistart"
  $PY scripts/plot_time.py --data results/control/control_seed$s.json
done
