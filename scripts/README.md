# scripts

General tools. The exact commands behind each experiment are in its `run.sh` under [experiments/](../experiments/).

| Script | Purpose | Output |
|---|---|---|
| `train.py` | trains one model on graphs generated on the fly | weights (`.pt`) and a training log (`.json`) |
| `eval_time.py` | runs every method for the same time on the same graphs | one `.json` with the full history of each run |
| `eval_search.py` | compares searches for one model at equal time | the same format as `eval_time.py` |
| `plot_time.py` | turns that file into a table and a figure | printed table, `_summary.json`, `.pdf`, `.png` |
| `eval_speed.py` | times one round of network passes for each form of attention | one `.json` |
| `eval_transfer.py` | applies the same weights to test graphs of a given size, next to classical solvers and the search without the network | one `.json` per size and device |
| `eval_escape.py` | how often one step improves a cut on which greedy moves are stuck | one `.json` |
| `eval_ipc.py` | compares our MQI with the authors' code of IPC | one `.json` |
| `baseline_gatti.py` | trains or evaluates the neural baseline of Gatti et al., in its own environment | weights and a training log, or one `.json` |
| `eval_networks.py` | searches for cuts of the five real networks with a time limit | one `.json` |
| `make_paper.py` | turns all result files into the tables and figures of the paper | `tables/*.tex`, `figs/*.pdf` |
| `paper_figures.py` | the figures, called by `make_paper.py` | |
| `eval_passes.py` | compares searches at a fixed number of passes, and the radius of the perturbations | `passes.json`, `radius.json` |

`--help` lists the options of each script.

**Timing.** `eval_time.py` uses one CPU core. SCT also runs on a GPU if there is one, as a separate entry. Times include the eigenvectors. The methods take turns on each graph in a rotating order, so a slow drift of the machine affects all of them. Use an otherwise idle machine.
