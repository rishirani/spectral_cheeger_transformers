# experiments

Each folder has a `README.md` with the question, the setup, the findings and the limits of the experiment, and a `run.sh` that reproduces it. The output is in [results/](../results/) under the same name.

| Experiment | Question | Status |
|---|---|---|
| [attention_forms](attention_forms/) | Should the modes see the cut, and what should be fed back between passes? | done: masking wins early and against full attention; feeding the modes back has the lowest mean after 10 s with simple chains |
| [search](search/) | How should cuts be proposed, pruned and refined at test time? | preliminary: one training seed |
| [control](control/) | Does the same search do as well without the network? | done, on validation graphs with 1,000 nodes: yes there. The final ablation is in transfer |
| [transfer](transfer/) | **The main comparison.** Do the same weights work on 100, 1,000 and 10,000 nodes? Includes the comparison with classical solvers and the search without the network at both sizes | done, with five training seeds in [seeds](seeds/): SCT beats the classical solvers at both sizes, and the search without the network at 10,000 |
| [model_choice](model_choice/) | Do more channels, or starting cuts taken from the search, give a better network? | done, on validation graphs: 16 channels, trained at 1,000 nodes, with moves after each pass |
| [ipc](ipc/) | Does refining with MQI instead of IPC put METIS at a disadvantage? | done: the cuts are the same, IPC is faster |
| [neural](neural/) | How does SCT compare with earlier neural methods? | done: both baselines are behind SCT or level with it on the real networks |
| [seeds](seeds/) | How much do results vary between training runs? | done: the conclusions hold for all five seeds |
| [networks](networks/) | Do weights trained on synthetic graphs work on real networks? | done: SCT finds the best known cut on four of five, as METIS does, and METIS is best on the fifth |
| [ablations](ablations/) | Which parts of the network matter? | done: attention over the modes matters most, then reading the current cut |
| [time_n1000](time_n1000/) | The first design: does SCT find better cuts than classical solvers in the same time? | preliminary: one training seed |

## Order of the runs

| Step | Command | Time on a laptop |
|---|---|---|
| 1 | `sh experiments/attention_forms/run.sh` | 2 hours, trains the first three models |
| 2 | `sh experiments/search/run.sh` | 1 hour |
| 3 | `sh experiments/control/run.sh`, then `run_gpu.sh` | 1.5 hours |
| 4 | `sh experiments/transfer/run.sh` | 10 hours, trains the model for 1,000 nodes |
| 5 | `sh experiments/model_choice/run.sh` | 9 hours, needs the models of steps 1 and 4 |
| any | `sh experiments/neural/run.sh` | 2 hours |
| any, after networks | `sh experiments/neural/neurocut.sh` | most of a day on one core |
| 6 | `sh experiments/seeds/run.sh` | 6 hours, trains the final model with four more seeds |
| 7 | `sh experiments/networks/run.sh` | 2 hours, needs the model chosen in step 5 |
| 8 | `sh experiments/ablations/run.sh` | about 7 hours, trains 26 small models |
| 9 | `sh experiments/attention_forms/seeds.sh` | 5 hours, two more seeds of the attention forms |
| any | `sh experiments/ipc/run.sh`, `sh experiments/time_n1000/run.sh` | minutes; 40 minutes |

The trained weights are in the repository, so every evaluation can also be run without training. Times are rough. Searches stop at a time limit, so their results vary a little with the machine and from run to run.

## Common setup

- **Graphs.** Five families: two blocks, many blocks, geometric, preferential attachment and roach. See `sct/graphs.py`.
- **Splits.** Training graphs are generated on the fly. Validation graphs are for choosing checkpoints and designs. Test graphs are for reported results only.
- **Refinement.** Every cut that any method proposes gets the same local refinement (`refine` in [csrc/](../csrc/)), except in `search`, `control` and `transfer`, where only selected cuts are refined.
- **Score.** Excess conductance over the best known cut, in percent. Lower is better. See [results/](../results/).
