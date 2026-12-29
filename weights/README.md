# weights

Each model has a `.pt` file with the weights and a `.json` file with its training log and settings. Load one with `sct.model.load(path)`.

| File | Form | Channels | Parameters | Trained at |
|---|---|---|---|---|
| `sct_full_c16_n100_seed0` | full attention | 16 | 6,224 | N = 100, 3,000 steps |
| `sct_shared_c16_n100_seed0` | masked | 16 | 6,224 | N = 100, 3,000 steps |
| `sct_full_c16_n100_seed1`, `seed2` | full attention | 16 | 6,224 | the same as seed 0, other training seeds |
| `sct_carry_c16_n100_seed1`, `seed2` | modes fed back | 16 | 6,224 | the same as seed 0, other training seeds |
| `sct_shared_c16_n100_seed1`, `seed2` | masked | 16 | 6,224 | the same as seed 0, other training seeds |
| `sct_carry_c16_n100_seed0` | modes fed back | 16 | 6,224 | N = 100, 3,000 steps |
| **`sct_shared_c16_n1000_seed0`**, the final model | masked | 16 | 6,224 | N = 1,000, 3,000 steps, batches of 16 |
| `sct_shared_c16_n1000_seed1` to `seed4` | masked | 16 | 6,224 | the same, other training seeds |
| `sct_shared_c32_n1000_seed0` | masked | 32 | 24,736 | the same |
| `sct_shared_c64_n1000_seed0` | masked | 64 | 98,624 | the same |
| `sct_stuck_c16_n100_seed0`, `sct_stuck_c16_n1000_seed0`, `sct_stuck_c32_n1000_seed0` | masked, half of the starting cuts taken from the search | in the name | as above | in the name |
| `ablations/` | the variants of [experiments/ablations/](../experiments/ablations/), three training seeds each | in the name, else 16 | 4,152 to 24,736 | N = 100, 3,000 steps |
| `gatti_seed0` | the baseline of [experiments/neural/](../experiments/neural/) | | | |

`.done` files mark finished trainings for the run scripts.

[sct/](../sct/) explains the three forms. The saved weights are those of the step with the lowest mean excess conductance on validation graphs, not of the last step. The training log lists that score every 250 steps, by graph family. It is measured with 10 passes from the spectral cut, without search or refinement.

Result files made before the renaming call `sct_full_c16_n100_seed0` by its old name, `sct_n100_seed0`.
