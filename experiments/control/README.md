# The search without the network: greedy iterated local search

The paper calls the first control below the *greedy iterated local search* (greedy ILS) baseline, and the second one *search only*.

**Question.** The [search](../search/) perturbs good cuts, improves them and keeps the best. Is the network needed for the middle step?

| Method | How a perturbed cut is improved |
|---|---|
| diverse beam 64 | one pass of SCT (masked form), then a sweep |
| control: single-node moves | the best single-node move, repeated until none lowers the conductance |
| control: no improvement | not at all |

Everything else is the same: beam, perturbations, random starts, and the rule for which cuts are refined. METIS and spectral multistart run beside them, both with every cut refined and with the same selective rule.

**Setup.** 50 validation graphs with 1,000 nodes (10 per family), two search seeds, 10 seconds per method and graph, one CPU core each, three graphs at a time. The search was chosen on the first five graphs of each family, and the other five are new to it.

**Run.** `sh experiments/control/run.sh`

**Findings.** Mean excess in percent over the best cut in any result file on validation graphs, averaged over both search seeds.

| Method | 0.3 s | 1 s | 3 s | 10 s | Best known cut found (%) | Cuts proposed |
|---|---|---|---|---|---|---|
| SCT | 2.19 | 1.38 | 0.94 | 0.67 | 62 | 8,020 |
| Control: single-node moves | 1.57 | 0.81 | 0.40 | 0.18 | 77 | 48,688 |
| Control: no improvement | 3.05 | 2.04 | 1.43 | 1.05 | 61 | 36,472 |
| METIS | 2.95 | 2.27 | 1.65 | 1.29 | 56 | 12,204 |
| METIS, every cut refined | 3.57 | 2.50 | 1.83 | 1.47 | 56 | 6,271 |
| Spectral multistart | 2.05 | 1.53 | 1.28 | 1.01 | 60 | 33,144 |
| Spectral multistart, every cut refined | 2.61 | 1.95 | 1.57 | 1.33 | 60 | 5,883 |

- **Single-node moves beat the network.** SCT ends better / equal / worse than this control on 3 / 31 / 16 graphs with one search seed and 2 / 31 / 17 with the other.
- **The reason is speed.** The control proposes about 6 times as many cuts. Stopped after as many cuts as SCT, it has a mean excess of 0.68%, against 0.67% for SCT.
- SCT is better than METIS (17 / 28 / 5 and 16 / 27 / 7) and spectral multistart (16 / 31 / 3 and 14 / 31 / 5) under the same refinement rule. Since the control does better still, this gain comes from the search.
- With no improvement step at all, the search has a higher mean excess than SCT, but the difference per graph is not conclusive (14 / 30 / 6 and 12 / 32 / 6).

## SCT followed by moves, and the GPU

`run_gpu.sh` adds a combination, one SCT pass followed by single-node moves, and runs SCT on a GPU. In the GPU run, the control and METIS use one CPU core, and one graph runs at a time (one search seed). Mean excess in percent after 10 seconds, on the same 50 graphs:

| Method | CPU | GPU |
|---|---|---|
| SCT | 0.67 | 0.52 |
| SCT, then single-node moves | 0.46 | 0.39 |
| Control: single-node moves | 0.18 | 0.17 |
| METIS | 1.29 | 1.33 |

- Moves after the pass help SCT: in the GPU run, better / equal / worse on 15 / 32 / 3 graphs.
- The combination still loses to the moves alone, on 2 / 37 / 11 graphs.
- The CPU runs were made before the search was changed to refine in the background on a GPU. That change does not affect the CPU.

**The final ablation is in [transfer](../transfer/).** The runs here use an earlier setup: weights trained at 100 nodes, and graphs with 1,000 nodes only. With the final setup on test graphs, greedy ILS is as good as SCT or better at 1,000 nodes, and SCT is better at 10,000.

**Limits.** One training seed.
