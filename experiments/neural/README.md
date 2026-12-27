# Neural baselines

**Question.** How does SCT compare with earlier neural methods for graph partitioning, trained on the same graph families?

**Setup.** The model of Gatti et al. (2021), *Deep Learning and Spectral Embedding for Graph Partitioning*, runs with the authors' networks and losses. It is trained on our five families with 100 to 1,000 nodes, for one hour per module on one CPU core. The checkpoint with the best sweep on validation graphs is kept. The authors' code has no license, so it is not in this repository. `run.sh` downloads it, and `scripts/baseline_gatti.py` reads the definitions of the networks from it.

**Run.** `sh experiments/neural/run.sh`

**Findings.** Not available yet.

**Limits.** One training seed. The graphs differ from the meshes that the authors train on.
