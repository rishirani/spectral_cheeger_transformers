# Real networks

**Question.** Do weights trained only on synthetic graphs find good cuts of real networks?

**Setup.** Five networks of different types from the SuiteSparse Matrix Collection. Each is reduced to its largest connected component, without edge weights or directions.

| Network | SuiteSparse name |
|---|---|
| Power grid | Newman/power |
| Road network | DIMACS10/luxembourg_osm |
| Collaboration network | SNAP/ca-GrQc |
| Communication network | SNAP/email-Enron |
| Finite-element mesh | DIMACS10/fe_4elt2 |

Every method has 60 seconds from the raw graph, including the eigenvectors, and three search seeds. One method runs at a time. SCT makes single-node moves after each pass, as in the other final comparisons. It runs on a GPU, there also without the moves, and on one CPU core, METIS on one core and on all cores, and the other methods on one core.

**Run.** `sh experiments/networks/run.sh`. The networks are downloaded into `data/`, which git ignores. The neural baseline runs after `sh experiments/neural/run.sh`, which installs its environment.

**Output.** `results/networks/`: one file per device, and `gatti.json` and `neurocut.json` for the neural baselines. `volume_share` is the share of the total degree on the smaller side of the cut.

**Findings.** Mean excess in percent over the best cut of any method, after 60 seconds, over three search seeds.

| Network | Nodes | Best conductance | SCT, GPU | SCT, one core | METIS + MQI, one core | METIS + MQI, ten cores | Multistart | Greedy ILS | Spectral cut |
|---|---|---|---|---|---|---|---|---|---|
| Power grid | 4,941 | 0.001656 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 48.63 |
| Road network | 114,599 | 0.000137 | 2.36 | 3.41 | **0.14** | 0.19 | 3.89 | 7.50 | 34.77 |
| Collaboration network | 4,158 | 0.002477 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Communication network | 33,696 | 0.004525 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Finite-element mesh | 11,143 | 0.003961 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |

- **Weights trained on synthetic graphs carry over.** SCT finds the best known cut on four of the five networks with every search seed.
- **These four networks do not separate the methods.** METIS, multistart and greedy ILS find the same cuts, and on the collaboration and communication networks the spectral cut is already the best one.
- **On the road network, METIS is clearly best.** SCT on the GPU comes second, ahead of multistart, the neural baseline and greedy ILS. It evaluates about 900 cuts there in 60 seconds, against about 1,650 for METIS on one core.
- **The moves after each pass matter on the road network:** without them, SCT on the GPU has a mean excess of 4.82.
- NeuroCUT is much slower and runs without the time limit, on three networks only. Its results are in [neural](../neural/).
- The neural baselines are in the table below.

The neural baselines return one cut and have no refinement step of their own. The table shows this cut, and what they reach with the refinement that all searches share. Gatti et al. also has repeated random starts for 60 seconds there. NeuroCUT runs once, for 1 to 10 hours.

| Network | Gatti et al., own cut | Gatti et al., with search and refinement | NeuroCUT, own cut | NeuroCUT, refined |
|---|---|---|---|---|
| Power grid | 77.92 | 0.00 | 96.46 | 23.94 |
| Road network | 262.08 | 7.33 | not run | not run |
| Collaboration network | 2,398.67 | 0.00 | 1,537.79 | 0.00 |
| Communication network | 874.10 | 1.84 | not run | not run |
| Finite-element mesh | 24.37 | 0.00 | 21.30 | 0.00 |

**Note.** In a first GPU run, a batch of 128 cuts of the road network did not fit into the memory of the GPU and no round finished in time. The search now splits large batches into pieces (`Bound.piece` in `sct/search.py`), which does not change its output. All five networks were run again.

**Limits.** One training seed. The best cut of a real network can be a very small group of nodes, so the conductance alone does not say whether a cut is balanced. See `volume_share`.
