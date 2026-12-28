#!/bin/sh
# Run from the top folder of the repository: trains the final model with four more seeds, two at a time.
set -e
PY=.venv/bin/python
train() { # seed
  f=weights/sct_shared_c16_n1000_seed$1
  [ -f $f.done ] || { $PY scripts/train.py --shared --n 1000 --batch 16 --val-graphs 5 --steps 3000 --seed $1 --out $f.pt; touch $f.done; }
}
train 1 & a=$!; train 2 & b=$!; wait $a; wait $b
train 3 & a=$!; train 4 & b=$!; wait $a; wait $b
