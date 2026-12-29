#!/bin/sh
# Run from the top folder of the repository, after run.sh and experiments/ablations/run.sh (which trains the masked form).
# Trains two more seeds of the other two forms, then repeats the timed comparison for each seed on an idle machine.
set -e
PY=.venv/bin/python
train() { # name, seed, options
  f=weights/sct_$1_c16_n100_seed$2; s=$2; shift 2
  [ -f $f.done ] || { $PY scripts/train.py --steps 3000 --seed $s "$@" --out $f.pt; touch $f.done; }
}
train full 1 & a=$!; train carry 1 --carry & b=$!; wait $a; wait $b
train full 2 & a=$!; train carry 2 --carry & b=$!; wait $a; wait $b
# All seeds are timed in one session, so that they see the same machine. This replaces the first run of seed 0.
OUT=results/attention_forms
for s in 0 1 2; do
  $PY scripts/eval_time.py --split val --graphs 5 --out $OUT/new_seed$s.json --weights \
    "Modes read cut=weights/sct_full_c16_n100_seed$s.pt" \
    "Shared modes=weights/sct_shared_c16_n100_seed$s.pt" \
    "Modes fed back=weights/sct_carry_c16_n100_seed$s.pt"
done
$PY scripts/eval_speed.py --out $OUT/new_speed.json --weights \
  "Modes read cut=weights/sct_full_c16_n100_seed0.pt" \
  "Shared modes=weights/sct_shared_c16_n100_seed0.pt" \
  "Modes fed back=weights/sct_carry_c16_n100_seed0.pt"
$PY scripts/eval_ablations.py --out results/ablations/ablations.json
mv $OUT/new_seed0.json $OUT/attention_forms.json
mv $OUT/new_seed1.json $OUT/attention_forms_seed1.json
mv $OUT/new_seed2.json $OUT/attention_forms_seed2.json
mv $OUT/new_speed.json $OUT/speed.json
$PY scripts/plot_time.py --data $OUT/attention_forms.json
