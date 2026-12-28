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

# Tests each new model like the seed 0 model: same test graphs, times and search. One run at a time, on an idle machine.
GPU=mps  # cuda on an NVIDIA GPU
for seed in 1 2 3 4; do
  for size in "100 1 30" "1000 10 10" "10000 60 10"; do # nodes, seconds, graphs per family
    set -- $size
    out=results/seeds/n$1_seed$seed.json
    [ -f $out ] || $PY scripts/eval_transfer.py --device $GPU --weights "SCT seed $seed=weights/sct_shared_c16_n1000_seed$seed.pt" \
      --beams "SCT seed $seed:sct+moves" --n $1 --budget $2 --graphs $3 --out $out
  done
done
