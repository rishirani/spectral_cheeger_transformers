#!/bin/sh
# Run from the top folder of the repository. Needs the weights from experiments/attention_forms.
set -e
PY=.venv/bin/python
OUT=results/search
MASKED=weights/sct_shared_c16_n100_seed0.pt
FED=weights/sct_carry_c16_n100_seed0.pt
# 1. All searches with the masked model.
$PY scripts/eval_search.py --jobs 3 --weights $MASKED --out $OUT/masked.json --searches "chains 17, refine all" "chains 17" "chains 64" \
  "beam 17" "beam 64" "beam 128" "diverse beam 17" "diverse beam 64" "diverse beam 128" "diverse beam 64, refined fed back"
$PY scripts/plot_time.py --data $OUT/masked.json
# "chains 128" was run separately, so it has its own file.
$PY scripts/eval_search.py --jobs 3 --weights $MASKED --searches "chains 128" --out $OUT/masked_chains128.json
# 2. The searches that keep chains, with the model whose modes are fed back. A pruned beam discards the modes that
#    a chain carries, so one pruned beam is included to show the effect.
$PY scripts/eval_search.py --jobs 3 --weights $FED --out $OUT/fed_back.json \
  --searches "chains 17, refine all" "chains 17" "chains 64" "beam 64"
$PY scripts/plot_time.py --data $OUT/fed_back.json
# 3. Two more search seeds for both forms.
for s in 2 3; do
  $PY scripts/eval_search.py --jobs 3 --weights $MASKED --seed $s --searches "chains 17" "diverse beam 64" --out $OUT/masked_seed$s.json
  $PY scripts/eval_search.py --jobs 3 --weights $FED --seed $s --searches "chains 17" --out $OUT/fed_back_seed$s.json
done
# 4. Quality against the number of passes, and the radius of the perturbations.
$PY scripts/eval_passes.py --weights $MASKED --out $OUT
