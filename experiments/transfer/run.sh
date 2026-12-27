#!/bin/sh
# Run from the top folder of the repository. Needs weights/sct_shared_c16_n100_seed0.pt from experiments/attention_forms.
set -e
PY=.venv/bin/python
SMALL="SCT trained at 100=weights/sct_shared_c16_n100_seed0.pt"
LARGE="SCT trained at 1000=weights/sct_shared_c16_n1000_seed0.pt"
[ -f weights/sct_shared_c16_n1000_seed0.pt ] || $PY scripts/train.py --n 1000 --batch 16 --val-graphs 5 --steps 3000 --seed 0 --shared --out weights/sct_shared_c16_n1000_seed0.pt
GPU=mps  # cuda on an NVIDIA GPU
for d in cpu $GPU; do
  $PY scripts/eval_transfer.py --device $d --weights "$SMALL" --n 100 --budget 1 --graphs 30 --out results/transfer/n100_$d.json
  $PY scripts/eval_transfer.py --device $d --weights "$SMALL" "$LARGE" --n 1000 --budget 10 --out results/transfer/n1000_$d.json
  $PY scripts/eval_transfer.py --device $d --weights "$SMALL" --n 10000 --budget 60 --out results/transfer/n10000_$d.json
done
