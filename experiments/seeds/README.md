# Training seeds

**Question.** How much do the results of the final model vary between training runs?

**Setup.** The final model of [model_choice](../model_choice/) (masked, 16 channels, trained at 1,000 nodes) is trained with four more seeds and the same settings.

Each new model runs the same search on the same test graphs as the seed 0 model in [transfer](../transfer/): 1 s at 100 nodes, 10 s at 1,000 nodes and 60 s at 10,000 nodes, on the GPU. The baselines are taken from that experiment.

**Run.** `sh experiments/seeds/run.sh` (about 6 hours: 2 for training, 4 for testing). Results go to `results/seeds/`, one file per size and seed; finished files are skipped.

**Findings.** Mean excess in percent. The reference for each graph is the best cut of any method or seed, so the values differ slightly from those in [transfer](../transfer/).

| | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | METIS, ten cores | Greedy ILS, ten cores |
|---|---|---|---|---|---|---|---|---|
| 1,000 nodes | **0.39** | 0.56 | 0.69 | 0.66 | 0.47 | 0.55 | 1.02 | 0.04 |
| 10,000 nodes | **0.25** | 0.40 | 0.31 | 0.34 | **0.25** | 0.31 | 2.02 | 0.92 |

Graphs on which each seed is better / equal / worse:

| Nodes | Against | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---|---|---|---|---|---|
| 1,000 | METIS, ten cores | 18 / 28 / 4 | 16 / 29 / 5 | 18 / 26 / 6 | 18 / 28 / 4 | 19 / 27 / 4 |
| 1,000 | Greedy ILS, one core | 3 / 39 / 8 | 2 / 38 / 10 | 1 / 40 / 9 | 0 / 41 / 9 | 1 / 39 / 10 |
| 10,000 | METIS, ten cores | 18 / 26 / 6 | 17 / 24 / 9 | 17 / 24 / 9 | 16 / 25 / 9 | 20 / 25 / 5 |
| 10,000 | Greedy ILS, one core | 24 / 25 / 1 | 23 / 25 / 2 | 21 / 25 / 4 | 23 / 25 / 2 | 26 / 24 / 0 |
| 10,000 | Greedy ILS, ten cores | 18 / 26 / 6 | 18 / 26 / 6 | 18 / 25 / 7 | 18 / 26 / 6 | 20 / 27 / 3 |

- **The conclusions hold for every seed.** Each one has a lower mean excess than METIS and spectral multistart at both sizes, and than greedy ILS at 10,000 nodes. Greedy ILS is better than each seed at 1,000 nodes.
- **Seed 0, used in the other experiments, is a favorable one.** It is the best seed at 1,000 nodes and level with the best at 10,000, so the mean over the seeds is the fairer summary.
- **By family.** At 10,000 nodes every seed is far ahead of METIS on graphs with many blocks (0.18 to 0.44 against 9.21) and ahead on preferential attachment (0.21 to 0.57 against 0.89). METIS on ten cores is ahead of every seed on geometric graphs (0.38 to 1.03 against 0.00) and on graphs with two blocks (0.24 to 0.26 against 0.00).
- **At 100 nodes** every seed finds the best known cut on at least 146 of the 150 graphs (mean excess 0.03 or less).

**Limits.** One search seed. SCT on one CPU core was only tested with training seed 0.
