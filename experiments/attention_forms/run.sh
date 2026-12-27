#!/bin/sh
# Run from the top folder of the repository. Trains the three forms, then compares them.
set -e
PY=.venv/bin/python
$PY scripts/train.py --steps 3000 --seed 0 --out weights/sct_full_c16_n100_seed0.pt
$PY scripts/train.py --steps 3000 --seed 0 --shared --out weights/sct_shared_c16_n100_seed0.pt
$PY scripts/train.py --steps 3000 --seed 0 --carry --out weights/sct_carry_c16_n100_seed0.pt
OUT=results/attention_forms/attention_forms.json
$PY scripts/eval_time.py --split val --graphs 5 --out $OUT --weights \
  "Modes read cut=weights/sct_full_c16_n100_seed0.pt" \
  "Shared modes=weights/sct_shared_c16_n100_seed0.pt" \
  "Modes fed back=weights/sct_carry_c16_n100_seed0.pt"
$PY scripts/plot_time.py --data $OUT
$PY scripts/eval_speed.py --out results/attention_forms/speed.json --weights \
  "Modes read cut=weights/sct_full_c16_n100_seed0.pt" \
  "Shared modes=weights/sct_shared_c16_n100_seed0.pt" \
  "Modes fed back=weights/sct_carry_c16_n100_seed0.pt"
