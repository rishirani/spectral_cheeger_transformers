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

**Output.** `results/networks/`: one file per device, and `gatti.json` for the neural baseline. `volume_share` is the share of the total degree on the smaller side of the cut.

**Findings.** Not available yet.

**Limits.** The best cut of a real network can be a very small group of nodes, so the conductance alone does not say whether a cut is balanced. See `volume_share`.
