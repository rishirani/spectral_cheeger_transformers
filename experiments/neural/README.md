# Neural baselines

**Question.** How does SCT compare with earlier neural methods for graph partitioning, trained on the same graph families?

**Setup.** The model of Gatti et al. (2021), *Deep Learning and Spectral Embedding for Graph Partitioning*, runs with the authors' networks and losses. It is trained on our five families with 100 to 1,000 nodes, for one hour per module on one CPU core. The checkpoint with the best sweep on validation graphs is kept. The authors' code has no license, so it is not in this repository. `run.sh` downloads it, and `scripts/baseline_gatti.py` reads the definitions of the networks from it.

NeuroCUT (Shah et al., 2023) also runs with the authors' code, which has no license either. It is trained for 150 epochs on 25 graphs of our families with 100 nodes, with the normalized cut as its objective, on one CPU core. It moves one node at a time, two moves per node, so it does not fit into the 60 seconds that the other methods have. It runs once, without a time limit, on the three real networks with at most 12,000 nodes. The two larger networks would take days.

**Run.** `sh experiments/neural/run.sh` for Gatti et al., then `sh experiments/neural/neurocut.sh` for NeuroCUT (most of a day).

**Findings.** See the table in [networks](../networks/). With random restarts and the shared refinement, the baseline finds the best known cut on three of five real networks, against four for SCT, and has a higher excess than SCT on the other two.

NeuroCUT, excess in percent over the best cut of any method (`results/networks/neurocut.json`):

| Network | NeuroCUT, its own cut | After the shared refinement | Time of the moves, one core |
|---|---|---|---|
| Power grid | 96.46 | 23.94 | 1.9 hours |
| Collaboration network | 1,537.79 | 0.00 | 1.2 hours |
| Finite-element mesh | 21.30 | 0.00 | 9.6 hours |

The refinement (MQI, then single-node moves) is not part of NeuroCUT. It is shown because every other search, including SCT, uses it. SCT finds the best known cut of all three within 60 seconds. The times were measured while other experiments ran, so they are only rough.

**Limits.** NeuroCUT is trained for the normalized cut, not for conductance, and gets one run without restarts. The other methods search repeatedly. One training seed. The graphs differ from the meshes that the authors train on.
