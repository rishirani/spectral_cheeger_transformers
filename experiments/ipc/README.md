# MQI against IPC

**Question.** The strongest classical method in the literature refines METIS cuts with the incremental parametric cut (IPC). We refine with MQI. Does this put METIS at a disadvantage?

**Setup.** Both look for the subset of the smaller side of a cut that has the lowest conductance. The authors' code of IPC and `mqi` in [csrc/](../../csrc/) refine the same 200 METIS cuts: 10 cuts on each of 20 validation graphs with 1,000 or 10,000 nodes. The time of IPC excludes reading the graph from a file.

**Run.** `sh experiments/ipc/run.sh` (downloads the code of IPC)

**Findings.**

- **The cuts are equally good.** The conductance is the same on all 200 cuts.
- **IPC is faster.** Mean time per cut in milliseconds:

| | 1,000 nodes | 10,000 nodes |
|---|---|---|
| IPC | 0.04 | 0.39 |
| `mqi`, first version | 0.43 | 21.9 |
| `mqi`, current version | 0.12 | 1.5 |

The first version solved every flow problem from scratch. The current one keeps the flow from one problem to the next, as IPC does. Runs in `results/attention_forms`, `results/search`, `results/control` and `results/time_n1000` used the first version. It gives the same cuts and takes longer, for every method alike.

**Limits.** At 10,000 nodes, making a METIS cut takes about 5 ms, so replacing `mqi` by IPC would still save METIS some time.
