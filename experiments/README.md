# experiments

Each folder has a `README.md` with the question, the setup, the findings and the limits of the experiment, and a `run.sh` that reproduces it. The output is in [results/](../results/) under the same name.

| Experiment | Question | Status |
|---|---|---|
| [attention_forms](attention_forms/) | Should the modes see the cut, and what should be fed back between passes? | preliminary: one training seed |
| [search](search/) | How should cuts be proposed, pruned and refined at test time? | preliminary: one training seed |
| [control](control/) | Does the same search do as well without the network? | preliminary: it does better, on one CPU core |
| [time_n1000](time_n1000/) | Does SCT find better cuts than classical solvers in the same time? | preliminary: one training seed |

## Common setup

- **Graphs.** Five families: two blocks, many blocks, geometric, preferential attachment and roach. See `sct/graphs.py`.
- **Splits.** Training graphs are generated on the fly. Validation graphs are for choosing checkpoints and designs. Test graphs are for reported results only.
- **Refinement.** Every cut that any method proposes gets the same local refinement (`refine` in [csrc/](../csrc/)), except in `search` and `control`, where only selected cuts are refined.
- **Score.** Excess conductance over the best known cut, in percent. Lower is better. See [results/](../results/).
