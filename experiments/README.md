# experiments

Each folder has a `README.md` with the question, the setup, the findings and the limits of the experiment, and a `run.sh` that reproduces it. The output is in [results/](../results/) under the same name.

| Experiment | Question | Status |
|---|---|---|
| [attention_forms](attention_forms/) | Should the modes see the cut, and what should be fed back between passes? | preliminary: one training seed |
| [search](search/) | How should cuts be proposed, pruned and refined at test time? | preliminary: one training seed |
| [control](control/) | Does the same search do as well without the network? | preliminary: it does better, on the CPU and against SCT on a GPU |
| [transfer](transfer/) | Do weights trained on 100 nodes work on 1,000 and 10,000? Includes the comparison with classical solvers and the search without the network at both sizes | preliminary: yes at 1,000; at 10,000 METIS is better |
| [time_n1000](time_n1000/) | The first design: does SCT find better cuts than classical solvers in the same time? | preliminary: one training seed |

## Common setup

- **Graphs.** Five families: two blocks, many blocks, geometric, preferential attachment and roach. See `sct/graphs.py`.
- **Splits.** Training graphs are generated on the fly. Validation graphs are for choosing checkpoints and designs. Test graphs are for reported results only.
- **Refinement.** Every cut that any method proposes gets the same local refinement (`refine` in [csrc/](../csrc/)), except in `search`, `control` and `transfer`, where only selected cuts are refined.
- **Score.** Excess conductance over the best known cut, in percent. Lower is better. See [results/](../results/).
