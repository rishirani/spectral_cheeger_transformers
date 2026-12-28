#!/bin/sh
# Run from the top folder of the repository. Trains every row with three seeds, two models at a time, then evaluates all.
# Finished models are skipped, so the script can be stopped and started again.
set -e
PY=.venv/bin/python
mkdir -p weights/ablations
{
  for seed in 0 1 2; do
    echo "weights/sct_shared_c16_n100_seed$seed --shared --seed $seed"
    for v in node_tied node_wise mixer softmax; do echo "weights/ablations/${v}_seed$seed --variant $v --seed $seed"; done
    echo "weights/ablations/channels32_seed$seed --shared --channels 32 --seed $seed"
    echo "weights/ablations/modes8_seed$seed --shared --modes 8 --seed $seed"
    echo "weights/ablations/modes48_seed$seed --shared --modes 48 --seed $seed"
    echo "weights/ablations/passes1_seed$seed --shared --passes 1 --seed $seed"
  done
} | xargs -P 2 -L 1 sh -ec 'out=$1; shift
  [ -f $out.done ] || { '$PY' scripts/train.py --steps 3000 "$@" --out $out.pt > $out.log 2>&1; touch $out.done; echo "$out"; }' train
$PY scripts/eval_ablations.py --out results/ablations/ablations.json
