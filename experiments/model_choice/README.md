# Choosing the model

**Question.** Which network should the search use? Two changes are tested, alone and together:

- **Starting cuts from the search.** In the search, the network mostly gets cuts that are already good. Here, half of the starting cuts in training are cuts that no single-node move can improve, and half of those are then perturbed as in the search (`--stuck 0.5`). The loss is the same, and no cut is used as a label.
- **More channels.** 32 and 64 instead of 16. The width belongs to the model and not to the graph: each model runs at every graph size with the same weights.

**Setup.** All models use the masked form, 3,000 training steps and training seed 0. Everything is measured on validation graphs, so that test graphs play no part in the choice.

| Measurement | Graphs | Files |
|---|---|---|
| full search, with and without single-node moves after each pass | 25 with 1,000 nodes for 10 s, 15 with 10,000 nodes for 20 s | `n1000_*.json`, `n10000_*.json` |
| escapes: how often one step improves a cut on which greedy moves are stuck | 25 of each size, 16 stuck cuts per graph, 8 tries each | `escape_*.json` |

SCT runs on a GPU, one graph at a time. The methods without a network (`*_other.json`) use one CPU core. Every timed run has the machine to itself, because three jobs at once slow each other down by about 30%.

**Run.** `sh experiments/model_choice/run.sh`

**Findings.** Mean excess over the best known cut in percent, with single-node moves after each pass. The last column is the average of the other two.

| Model | 1,000 nodes | 10,000 nodes | Average |
|---|---|---|---|
| **16 channels, trained at 1,000 nodes** | 0.19 | 1.12 | **0.65** |
| 32 channels, trained at 1,000 | 0.41 | 1.18 | 0.79 |
| 16 channels, trained at 1,000, starting cuts from the search | 0.58 | 1.10 | 0.84 |
| 16 channels, trained at 100, starting cuts from the search | 0.31 | 1.44 | 0.88 |
| 16 channels, trained at 100 | 0.47 | 1.39 | 0.93 |
| 64 channels, trained at 1,000 | 0.48 | 1.41 | 0.94 |
| 32 channels, trained at 1,000, starting cuts from the search | 0.45 | 1.45 | 0.95 |
| *without a network:* single-node moves (greedy ILS) | 0.17 | 3.32 | 1.74 |
| *without a network:* METIS + MQI | 1.20 | 2.39 | 1.80 |
| *without a network:* spectral multistart | 0.94 | 4.57 | 2.75 |

- **Moves after each pass help every model.** For the chosen model the excess falls from 0.59 to 0.19 at 1,000 nodes and from 3.14 to 1.12 at 10,000.
- **At 10,000 nodes the network adds something that greedy moves lack.** SCT + moves is better than greedy ILS on 9 graphs, equal on 4 and worse on 2. At 1,000 nodes it is 1, 19 and 5.
- **More channels do not help.** Each pass costs more, so fewer cuts are tried in the same time.
- **Starting cuts from the search do not help** on average, so the final model is trained without them.

**Tuning.** Batch width and perturbation radius, for the chosen model and for greedy ILS (`tuning_*.json`). The excess is slightly higher than above because these runs found better cuts to compare with.

| | SCT + moves: 1,000 | 10,000 | Average | Greedy ILS: 1,000 | 10,000 | Average |
|---|---|---|---|---|---|---|
| width 32 | 0.44 | 1.37 | 0.90 | 0.29 | 2.57 | **1.43** |
| width 64, radius 0.2 (default) | 0.33 | 1.17 | 0.75 | 0.31 | 3.37 | 1.84 |
| width 128 | 0.31 | 0.85 | **0.58** | 0.25 | 3.19 | 1.72 |
| width 256 | 0.24 | 1.39 | 0.82 | | | |
| radius 0.05 | 0.42 | 1.58 | 1.00 | 0.18 | 3.04 | 1.61 |

The final comparison in [transfer](../transfer/) uses width 128 for SCT and 32 for greedy ILS.

**Limits.** One training seed and one search seed per model, and few graphs, so small differences may be noise. The best of several settings looks better on these graphs than it would on new ones, which is why the final comparison uses unused test graphs. SCT has a GPU, the other methods have one CPU core.
