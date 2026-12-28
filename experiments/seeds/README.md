# Training seeds

**Question.** How much do the results of the final model vary between training runs?

**Setup.** The final model of [model_choice](../model_choice/) (masked, 16 channels, trained at 1,000 nodes) is trained with four more seeds and the same settings.

Each new model runs the same search on the same 50 test graphs per size as the seed 0 model in [transfer](../transfer/): 10 s at 1,000 nodes and 60 s at 10,000 nodes, on the GPU. The baselines are taken from that experiment.

**Run.** `sh experiments/seeds/run.sh` (about 6 hours: 2 for training, 4 for testing). Results go to `results/seeds/`, one file per size and seed; finished files are skipped.

**Findings.** Not available yet.
