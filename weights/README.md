# weights

Each model has a `.pt` file with the weights and a `.json` file with its training log and settings. Load one with `sct.model.load(path)`.

| File | Form | Channels | Parameters | Trained at |
|---|---|---|---|---|
| `sct_full_c16_n100_seed0` | full attention | 16 | 6,224 | N = 100, 3,000 steps |
| `sct_shared_c16_n100_seed0` | masked | 16 | 6,224 | N = 100, 3,000 steps |
| `sct_carry_c16_n100_seed0` | modes fed back | 16 | 6,224 | N = 100, 3,000 steps |
| `sct_shared_c16_n1000_seed0` | masked | 16 | 6,224 | N = 1,000, 3,000 steps, batches of 16 |

[sct/](../sct/) explains the three forms. The saved weights are those of the step with the lowest mean excess conductance on validation graphs, not of the last step. The training log lists that score every 250 steps, by graph family. It is measured with 10 passes from the spectral cut, without search or refinement.

Result files made before the renaming call `sct_full_c16_n100_seed0` by its old name, `sct_n100_seed0`.
