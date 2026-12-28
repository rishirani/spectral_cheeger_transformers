# Transfer across graph sizes

**Question.** SCT shares its weights across nodes, so a model trained on graphs with 100 nodes runs on graphs of any size. Does it still find good cuts there?

**Setup.** The masked network, trained at 100 nodes and at 1,000 nodes, is applied to unused test graphs with 100, 1,000 and 10,000 nodes: 30 graphs per family at 100 nodes and 10 at the other sizes. The search settings come from [model_choice](../model_choice/), which used validation graphs only.

| Method | Time | Hardware | Refinement |
|---|---|---|---|
| spectral cut; SCT, 1 and 10 passes from it | as long as it takes | one CPU core | none |
| METIS + MQI, time of 10 passes | the time of 10 passes of SCT, and at least one restart | one CPU core | every cut |
| **SCT**: diverse beam, a pass and then single-node moves, 128 cuts per batch | 1, 10 and 60 seconds at the three sizes | GPU, and one CPU core | selected cuts |
| SCT without the moves | the same | GPU | selected cuts |
| METIS + MQI | the same | one CPU core, and all ten | selected cuts |
| spectral multistart | the same | one CPU core | selected cuts |
| the same beam without the network, see [control](../control/): moves only (greedy ILS, 32 cuts per batch), or nothing | the same | one CPU core; greedy ILS also on all ten | selected cuts |

Times include the eigenvectors. Every timed run has the machine to itself.

**Run.** `sh experiments/transfer/run.sh`

**Findings.** Mean excess in percent over the best cut that any method in this experiment found. All SCT results on this page use the first training seed, which has the lowest mean excess of five at 1,000 nodes and is level with the lowest at 10,000. [seeds](../seeds/) has the other four.

| Method | N = 100 | N = 1,000 | N = 10,000 |
|---|---|---|---|
| Spectral cut | 6.00 | 21.50 | 28.84 |
| SCT trained at 100, 10 passes | 2.49 | 11.32 | 27.57 |
| SCT trained at 1,000, 10 passes | 2.92 | 11.87 | 22.21 |
| METIS + MQI, time of 10 passes | 0.37 | 5.31 | 6.16 |
| **SCT trained at 1,000, GPU** | 0.01 | 0.39 | **0.20** |
| SCT trained at 1,000, one core | 0.01 | 0.51 | 0.29 |
| SCT trained at 100, GPU | 0.00 | 0.60 | 1.14 |
| SCT trained at 1,000 without moves, GPU | 0.01 | 0.72 | 1.74 |
| METIS + MQI, one core | 0.00 | 1.58 | 2.28 |
| METIS + MQI, ten cores | 0.00 | 1.02 | 1.97 |
| Spectral multistart, one core | 0.03 | 1.22 | 4.12 |
| Greedy ILS, one core | 0.00 | 0.28 | 1.03 |
| Greedy ILS, ten cores | 0.00 | **0.04** | 0.87 |
| Same beam, no improvement, one core | 0.02 | 1.37 | 4.62 |

Graphs on which SCT (trained at 1,000 nodes) is better / equal / worse, with the p-value of a two-sided sign test:

| SCT on | Against | N = 1,000 | N = 10,000 |
|---|---|---|---|
| GPU | METIS + MQI, one core | 19 / 27 / 4 (0.003) | 21 / 23 / 6 (0.006) |
| GPU | METIS + MQI, ten cores | 18 / 28 / 4 (0.004) | 18 / 25 / 7 (0.043) |
| GPU | Spectral multistart, one core | 17 / 32 / 1 (< 0.001) | 26 / 23 / 1 (< 0.001) |
| GPU | Greedy ILS, one core | 3 / 39 / 8 (0.227) | 25 / 24 / 1 (< 0.001) |
| GPU | Greedy ILS, ten cores | 1 / 36 / 13 (0.002) | 18 / 26 / 6 (0.023) |
| one core | METIS + MQI, one core | 19 / 26 / 5 (0.007) | 21 / 22 / 7 (0.013) |
| one core | Greedy ILS, one core | 1 / 39 / 10 (0.012) | 22 / 24 / 4 (< 0.001) |

- **SCT beats the classical solvers on average at both sizes,** also on one CPU core and against METIS on all ten.
- **The gain depends on the family.** It is largest on graphs with many blocks (0.03 against 9.05 for METIS on ten cores at 10,000 nodes). METIS on ten cores is slightly better on graphs with two blocks, and on geometric graphs at 10,000 nodes. All searches find the same cuts on roach graphs.
- **The network pays off at 10,000 nodes and not at 1,000.** Greedy ILS, the same search without the network, is as good or better at 1,000 nodes and worse at 10,000.
- **Transfer.** Weights trained at 1,000 nodes work at 10,000. Weights trained at 100 have a lower mean excess than METIS on one core there, but the paired result is not conclusive (18 / 20 / 12).
- At 100 nodes, every search finds the best known cut on nearly all graphs, so this size cannot separate them.

**Limits.** One training seed per model here (five for the final model in [seeds](../seeds/)) and one search seed. Synthetic graphs only. An earlier version of this experiment, with 64 cuts per batch, no moves after a pass and weights trained at 100 nodes, lost to METIS and greedy ILS at 10,000 nodes; it used other test graphs and is in the history of this repository.
