#!/bin/sh
# Run from the top folder of the repository, on an otherwise idle machine. Needs the models of
# experiments/attention_forms and experiments/transfer. Finished steps are skipped, so it can be restarted.
set -e
PY=.venv/bin/python
GPU=mps  # cuda on an NVIDIA GPU
OUT=results/model_choice
W=weights

train() { # name, options
  f=$W/$1.pt; shift
  [ -f "${f%.pt}.done" ] || { $PY scripts/train.py --shared --steps 3000 --seed 0 --out $f "$@"; touch "${f%.pt}.done"; }
}
evaluate() { # name of the weights: the full search on validation graphs, and escapes from stuck cuts
  [ -f $OUT/n1000_$1.json ] || $PY scripts/eval_search.py --device $GPU --weights $W/$1.pt --n 1000 --graphs 5 --budget 10 \
    --searches "diverse beam 64" "SCT + moves" --out $OUT/n1000_$1.json
  [ -f $OUT/n10000_$1.json ] || $PY scripts/eval_search.py --device $GPU --weights $W/$1.pt --n 10000 --graphs 3 --budget 20 \
    --searches "diverse beam 64" "SCT + moves" --out $OUT/n10000_$1.json
  [ -f $OUT/escape_$1.json ] || $PY scripts/eval_escape.py --device $GPU --weights "$1=$W/$1.pt" --out $OUT/escape_$1.json
}

LARGE="--n 1000 --batch 16 --val-graphs 5"
# training is not timed, so two models can share the GPU
train sct_stuck_c16_n100_seed0 --stuck 0.5 &
train sct_stuck_c16_n1000_seed0 --stuck 0.5 $LARGE &
wait
train sct_shared_c32_n1000_seed0 --channels 32 $LARGE &
train sct_stuck_c32_n1000_seed0 --stuck 0.5 --channels 32 $LARGE &
wait
# methods without a network, on the same graphs
[ -f $OUT/n1000_other.json ] || $PY scripts/eval_search.py --weights $W/sct_shared_c16_n100_seed0.pt --n 1000 --graphs 5 --budget 10 \
  --searches "control: single-node moves" "METIS" "multistart" --out $OUT/n1000_other.json
[ -f $OUT/n10000_other.json ] || $PY scripts/eval_search.py --weights $W/sct_shared_c16_n100_seed0.pt --n 10000 --graphs 3 --budget 20 \
  --searches "control: single-node moves" "METIS" "multistart" --out $OUT/n10000_other.json
for m in shared_c16_n100 shared_c16_n1000 stuck_c16_n100 stuck_c16_n1000 shared_c32_n1000 stuck_c32_n1000; do
  evaluate sct_${m}_seed0
done
train sct_shared_c64_n1000_seed0 --channels 64 $LARGE
evaluate sct_shared_c64_n1000_seed0

# batch width and perturbation radius for the chosen model, and for the same search without the network
tune() { # n, graphs, seconds
  [ -f $OUT/tuning_n$1_sct.json ] || $PY scripts/eval_search.py --device $GPU --weights $W/sct_shared_c16_n1000_seed0.pt --n $1 --graphs $2 --budget $3 \
    --searches "SCT + moves, width 32" "SCT + moves, width 128" "SCT + moves, width 256" "SCT + moves, radius 0.05" --out $OUT/tuning_n$1_sct.json
  [ -f $OUT/tuning_n$1_other.json ] || $PY scripts/eval_search.py --weights $W/sct_shared_c16_n1000_seed0.pt --n $1 --graphs $2 --budget $3 \
    --searches "control: single-node moves, width 32" "control: single-node moves, width 128" "control: single-node moves, radius 0.05" --out $OUT/tuning_n$1_other.json
}
tune 1000 5 10
tune 10000 3 20
