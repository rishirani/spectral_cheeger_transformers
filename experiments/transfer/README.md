# Transfer across graph sizes

**Question.** SCT shares its weights across nodes, so a model trained on graphs with 100 nodes runs on graphs of any size. Does it still find good cuts there?

**Setup.** The masked model trained at 100 nodes is applied to unused test graphs with 100, 1,000 and 10,000 nodes. It is compared with the same network trained at 1,000 nodes, with batches of 16 graphs instead of 64, to separate the cost of transfer from the difficulty of larger graphs. There are 30 graphs per family at 100 nodes and 10 at the other sizes.

| Method | Time | Refinement |
|---|---|---|
| spectral cut | eigenvectors and one sweep | none |
| SCT, 1 and 10 passes from the spectral cut | as long as it takes | none |
| METIS + MQI, time of 10 passes | the time of 10 passes of SCT, and at least one restart | every cut |
| beam search with SCT | 1, 10 and 60 seconds at the three sizes | selected cuts |
| the same search without the network, see [control](../control/) | the same | selected cuts |
| METIS + MQI, spectral multistart | the same | selected cuts |

Times include the eigenvectors. Every method uses one CPU core, and three graphs run at a time. The beam search with SCT also runs on a GPU, one graph at a time.

**Run.** `sh experiments/transfer/run.sh`

> The results are being updated: every method now uses a faster MQI, and the model trained at 1,000 nodes runs at all three sizes. The numbers below are from the first run, with the model trained at 100 nodes unless stated otherwise.

**Findings.** Mean excess in percent over the best cut that any method in this experiment found.

| Method | N = 100 | N = 1,000 | N = 10,000 |
|---|---|---|---|
| Spectral cut | 5.56 | 21.96 | 27.96 |
| SCT, 1 pass | 2.91 | 18.39 | 27.96 |
| SCT, 10 passes | 1.35 | 11.31 | 27.47 |
| SCT trained at 1,000 nodes, 10 passes | | 12.03 | |
| METIS + MQI, time of 10 passes | 0.17 | 7.39 | 9.74 |
| **SCT, beam, GPU** | 0.00 | **0.46** | 2.74 |
| SCT, beam, CPU | 0.00 | 0.55 | 2.93 |
| SCT trained at 1,000 nodes, beam, GPU | | 0.41 | |
| SCT trained at 1,000 nodes, beam, CPU | | 0.54 | |
| METIS + MQI | 0.00 | 1.34 | **1.19** |
| Spectral multistart | 0.01 | 0.98 | 2.62 |
| Same beam, single-node moves (greedy ILS) | 0.00 | 0.09 | 1.06 |
| Same beam, no improvement | 0.01 | 1.15 | 4.06 |

Graphs on which SCT (trained at 100 nodes, beam) is better / equal / worse:

| Against | N = 1,000, GPU | N = 1,000, CPU | N = 10,000, GPU | N = 10,000, CPU |
|---|---|---|---|---|
| METIS + MQI | 17 / 27 / 6 | 17 / 26 / 7 | 8 / 14 / 28 | 5 / 14 / 31 |
| Spectral multistart | 18 / 31 / 1 | 16 / 31 / 3 | 17 / 18 / 15 | 14 / 18 / 18 |
| Greedy ILS | 2 / 31 / 17 | 0 / 33 / 17 | 9 / 18 / 23 | 7 / 18 / 25 |
| Same beam, no improvement | 19 / 29 / 2 | 17 / 31 / 2 | 23 / 20 / 7 | 22 / 20 / 8 |

- **From 100 to 1,000 nodes, transfer costs little** with the beam. The model trained at 1,000 nodes is slightly better (it wins on 12 graphs and loses on 3 on the GPU).
- **At 10,000 nodes the network itself transfers poorly.** One pass improves the spectral cut on none of the 50 graphs, and 10 passes on 11. The eigenvectors are accurate at this size, so they are not the cause.
- **SCT beats the classical solvers at 1,000 nodes, and METIS beats SCT at 10,000.** SCT loses most on graphs with many blocks and on geometric graphs.
- **Greedy ILS beats SCT at both sizes.** SCT beats the same search with no improvement step at both sizes, so the network does contribute.
- The GPU more than doubles the number of cuts that SCT proposes. The gain in quality is small.
- At 100 nodes, every search finds the best known cut on nearly all graphs, so this size cannot separate them.

**Limits.** One training seed per model and one search seed. No model was trained at 10,000 nodes, so the loss from transfer cannot be separated there from the difficulty of large graphs. METIS uses one CPU core also in the comparison with the GPU, and METIS + IPC has not been run.
