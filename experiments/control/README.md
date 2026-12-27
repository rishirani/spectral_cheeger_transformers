# The search without the network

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
| SCT | 2.16 | 1.35 | 0.92 | 0.65 | 65 | 8,020 |
| Control: single-node moves | 1.55 | 0.79 | 0.38 | 0.15 | 81 | 48,688 |
| Control: no improvement | 3.02 | 2.02 | 1.41 | 1.03 | 61 | 36,472 |
| METIS | 2.93 | 2.24 | 1.63 | 1.26 | 58 | 12,204 |
| METIS, every cut refined | 3.55 | 2.48 | 1.80 | 1.44 | 56 | 6,271 |
| Spectral multistart | 2.02 | 1.51 | 1.25 | 0.99 | 60 | 33,144 |
| Spectral multistart, every cut refined | 2.58 | 1.92 | 1.55 | 1.31 | 60 | 5,883 |

- **Single-node moves beat the network.** SCT ends better / equal / worse than this control on 3 / 31 / 16 graphs with one search seed and 2 / 31 / 17 with the other.
- **The reason is speed.** The control proposes about 6 times as many cuts. Stopped after as many cuts as SCT, it has a mean excess of 0.66%, against 0.65% for SCT.
- SCT is better than METIS (17 / 28 / 5 and 16 / 27 / 7) and spectral multistart (16 / 31 / 3 and 14 / 31 / 5) under the same refinement rule. Since the control does better still, this gain comes from the search.
- With no improvement step at all, the search has a higher mean excess than SCT, but the difference per graph is not conclusive (14 / 30 / 6 and 12 / 32 / 6).

**Limits.** One training seed, one graph size and the CPU only. Not tested: the GPU, larger graphs, and a network trained on the cuts that this search produces.
