# results

One folder per experiment, with the same name as in [experiments/](../experiments/), which explains what was run and what it shows.

Files written by `scripts/eval_time.py` and `scripts/eval_search.py` have two parts:

- `meta`: the settings, machine and date.
- `records`: one entry per method and graph.

| Field of a record | Meaning |
|---|---|
| `family`, `graph`, `n`, `m` | which graph, its nodes and edges |
| `method` | which method |
| `best` | lowest conductance found |
| `trace` | every improvement, as pairs of time in seconds and conductance |
| `candidates`, `distinct` | cuts proposed, and different cuts among them |
| `rounds`, `seconds` | rounds or restarts made, and time used |

**Excess conductance** is how much worse a cut is than the best cut known for the graph, in percent. The best known cut is the best one that any method found, in the same file or in the files that an experiment's README names. It is not proven optimal.

`_summary.json`, `.pdf` and `.png` are made from the main file by `scripts/plot_time.py`.

`scripts/eval_transfer.py` writes the same format. Its records of single passes and of the short METIS run have no `trace`.

Three files have other fields:

- `search/passes.json` and `search/radius.json` come from runs with a fixed number of passes (`passes`). They have `counts` in place of `trace`: pairs of the number of cuts proposed and conductance.
- `attention_forms/speed.json` has the time in milliseconds of each repeated round of passes (`ms`) and its median.
