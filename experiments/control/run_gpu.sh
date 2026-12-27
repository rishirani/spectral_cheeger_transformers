#!/bin/sh
# Run from the top folder of the repository, on an otherwise idle machine. Use --device cuda on an NVIDIA GPU.
# SCT followed by single-node moves on the CPU, in the setup of run.sh. Then SCT on a GPU, one graph at a time,
# with the control on one CPU core in the same run.
set -e
PY=.venv/bin/python
W=weights/sct_shared_c16_n100_seed0.pt
for s in 1 2; do
  $PY scripts/eval_search.py --jobs 3 --weights $W --graphs 10 --seed $s --searches "SCT + moves" --out results/control/combined_seed$s.json
done
$PY scripts/eval_search.py --device mps --weights $W --graphs 10 --seed 1 --out results/control/gpu_seed1.json \
  --searches "diverse beam 64" "SCT + moves" "control: single-node moves" "METIS"
