#!/bin/sh
# Run from the top folder of the repository. Needs weights/sct_shared_c16_n100_seed0.pt from experiments/attention_forms.
set -e
PY=.venv/bin/python
SMALL="SCT trained at 100=weights/sct_shared_c16_n100_seed0.pt"
LARGE="SCT trained at 1000=weights/sct_shared_c16_n1000_seed0.pt"
[ -f weights/sct_shared_c16_n1000_seed0.pt ] || $PY scripts/train.py --n 1000 --batch 16 --val-graphs 5 --steps 3000 --seed 0 --shared --out weights/sct_shared_c16_n1000_seed0.pt
GPU=mps  # cuda on an NVIDIA GPU
final() { # nodes, seconds, graphs per family
  $PY scripts/eval_transfer.py --device $GPU --weights "$SMALL" "$LARGE" --beams "SCT trained at 100:sct+moves" "SCT trained at 1000:sct+moves" "SCT trained at 1000:sct" \
    --n $1 --budget $2 --graphs $3 --out results/transfer/n$1_$GPU.json
  $PY scripts/eval_transfer.py --device cpu --weights "$SMALL" "$LARGE" --beams "SCT trained at 1000:sct+moves" \
    --n $1 --budget $2 --graphs $3 --out results/transfer/n$1_cpu.json
}
final 100 1 30
final 1000 10 10
final 10000 60 10
