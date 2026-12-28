#!/bin/sh
# Run from the top folder of the repository, on an otherwise idle machine. The weights are the model chosen in experiments/model_choice.
set -e
PY=.venv/bin/python
MODEL="SCT=${WEIGHTS:-weights/sct_shared_c16_n1000_seed0.pt}"
GPU=mps  # cuda on an NVIDIA GPU
$PY scripts/eval_networks.py --device $GPU --weights "$MODEL" --steps sct sct+moves --out results/networks/$GPU.json
$PY scripts/eval_networks.py --device cpu --weights "$MODEL" --steps sct+moves --out results/networks/cpu.json
[ ! -d build/baselines ] || build/baselines/bin/python -W ignore scripts/baseline_gatti.py --code build/gatti/training.py --evaluate weights/gatti_seed0.pt --networks --budget 60 --search-seeds 3 --out results/networks/gatti.json
