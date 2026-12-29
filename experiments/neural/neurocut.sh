#!/bin/sh
# Run from the top folder of the repository, after run.sh (which installs the environment) and experiments/networks/run.sh.
# Downloads the authors' code into build/, which git ignores. Takes most of a day on one CPU core.
set -e
CODE=build/neurocut; TOP=$PWD
[ -d $CODE ] || { git clone https://github.com/idea-iitd/NeuroCUT $CODE; git -C $CODE checkout f98aaad5b435bf0f7160ede0e4add0a79af7e749; }
[ -d $CODE/data/sct ] || .venv/bin/python scripts/neurocut_export.py $CODE/data/sct
(cd $CODE/src && PYTHONPATH=$TOP/scripts/neurocut_shims MPLBACKEND=agg OMP_NUM_THREADS=1 $TOP/build/baselines/bin/python -W ignore main.py \
  --train sct --embedding Lipschitz_rw_only --anchors 35 --epochs 150 --need_training true --norm percentile \
  --modelScore ModelLocalLinkPred --model_name graphsage --num_layers 2 --iter_update_params 2 --initial_type kmeans_Linf \
  --scoring_func mlp --num_perturbation 2 --node_select true --node_select_heuristic diff_max_balanced --pool mean \
  --update_reward last --hops 2 --cuttype normalised --num_run 1 --gpu 0) > $CODE/run.log 2>&1
.venv/bin/python scripts/score_neurocut.py $CODE/results/sct_*/test_set --log $CODE/run.log --out results/networks/neurocut.json
