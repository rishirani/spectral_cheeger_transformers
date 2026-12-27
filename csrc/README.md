# csrc: cut routines in C++

`cuts.cpp` is compiled on first use by `sct/cuts.py`, into `build/`. All methods share these routines, so differences between methods do not come from the implementation of the refinement.

| Function | What it does |
|---|---|
| `sweep` | sorts the nodes by a score and returns the best of the n-1 threshold cuts |
| `moves` | moves single nodes across the cut as long as this lowers the conductance |
| `mqi` | finds the best subset of the smaller side by repeated maximum flows (Lang and Rao, 2004), keeping the flow from one to the next as in the incremental parametric cut of Hochbaum (2024) |
| `refine` | `mqi`, then `moves`, then `mqi` again if the moves helped; applied to every candidate of every method |
| `perturb` | flips a random connected group of nodes at the boundary of a cut, or scattered nodes |

`tests/` checks `sweep`, `moves` and `mqi` against brute force on small graphs. [experiments/ipc/](../experiments/ipc/) checks `mqi` against the authors' code of IPC.
