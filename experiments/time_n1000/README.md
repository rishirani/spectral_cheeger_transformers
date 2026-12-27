# Quality against time at N = 1,000

**Question.** Does SCT find better cuts than classical solvers in the same wall-clock time?

**Setup.** 50 test graphs with 1,000 nodes, 10 per family. Every method gets 10 seconds per graph.

| Method | What it does until the time is up |
|---|---|
| METIS + MQI | restarts METIS with random seeds, size targets and imbalances |
| Spectral multistart | sweeps the low modes, then random combinations of them |
| SCT (CPU) | beam search with 8 random starts and 8 perturbed cuts per round |
| SCT (GPU) | the same, on the laptop's GPU |

All but the last use one CPU core. The model is `weights/sct_full_c16_n100_seed0`: full attention, 16 channels, trained on graphs with 100 nodes.

**Run.** `sh experiments/time_n1000/run.sh` (about 35 minutes for the comparison)

**Findings.** Mean excess conductance over the best known cut, in percent:

| Method | 0.1 s | 1 s | 10 s | Best known cut found |
|---|---|---|---|---|
| METIS + MQI | 3.38 | 1.72 | 0.67 | 70% |
| Spectral multistart | 2.99 | 1.20 | 0.68 | 68% |
| SCT (CPU) | 5.70 | 2.07 | 0.78 | 68% |
| SCT (GPU) | 5.70 | 1.31 | 0.41 | 78% |

- On one CPU core, SCT is level with the classical methods after 10 seconds, and behind them at short times.
- On the GPU, SCT has the lowest mean after 10 seconds. Against METIS + MQI it is better on 13 graphs, equal on 29 and worse on 8, which is not a clear difference.
- It depends on the family. METIS + MQI is best on two blocks, multistart on many blocks, and SCT on the GPU on preferential attachment. All methods reach the best known cut on geometric and roach graphs.

![Excess conductance against time](../../results/time_n1000/time_n1000.png)

**Limits.** One training seed. The perturbation radius was not tuned. METIS + IPC is not included, and METIS used one core. The machine was a laptop without a fan. The experiment does not separate what the network contributes from what the search and the refinement contribute.
