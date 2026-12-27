#!/bin/sh
# Run from the top folder of the repository. Downloads and compiles the authors' code of IPC in build/, which git ignores.
# That code has its own license, for educational, research and not-for-profit use.
set -e
D=build/ipc
[ -d $D ] || git clone --depth 1 https://github.com/hochbaumGroup/Incremental-parametric-HPF-for-conductance_star-v2 $D
mkdir -p $D/bin
${CC:-cc} -O3 -w -o $D/bin/incremental $D/src/2.0/IPC-conductance.c -lm
.venv/bin/python -W ignore scripts/eval_ipc.py --binary $D/bin/incremental --out results/ipc/ipc.json
