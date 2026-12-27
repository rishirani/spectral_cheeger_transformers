#!/bin/sh
# Run from the top folder of the repository. Downloads the authors' code into build/, which git ignores.
set -e
[ -d build/gatti ] || git clone --depth 1 https://github.com/alga-hopf/dl-spectral-graph-partitioning build/gatti
[ -d build/baselines ] || { python3 -m venv build/baselines; build/baselines/bin/pip install -r requirements-baselines.txt; build/baselines/bin/pip install --no-build-isolation torch-cluster==1.6.3; }
build/baselines/bin/python -W ignore scripts/baseline_gatti.py --code build/gatti/training.py --minutes 60 --out weights/gatti_seed0.pt
