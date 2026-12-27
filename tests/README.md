# tests

```sh
.venv/bin/python -m pytest -q                  # all, a few seconds
.venv/bin/python -m pytest -q -k symmetries    # one group
```

| Test | What it establishes |
|---|---|
| `test_cut_routines_against_brute_force` | sweep, single-node moves and MQI are correct on graphs with up to 12 nodes |
| `test_loss_equals_ncut_on_cuts_and_is_tight` | the loss equals the normalized cut on cuts, and optimization cannot push it below the bound of the tightness theorem |
| `test_model_symmetries_size_and_padding` | relabeling nodes permutes the output, eigenvector signs do not matter, negating the cut negates the output, and the same weights run at 100 and 5,000 nodes; for all three forms |
| `test_shared_modes_equal_masked_attention` | the cached computation of the masked form equals the full layer with the mask |
| `test_carried_modes` | when modes are fed back, every chain keeps its own and new cuts start from the true modes |
| `test_families_and_modes` | generated graphs are valid, and the computed modes solve the eigenvalue problem |
| `test_perturb_stays_in_ball` | perturbations flip at least one node and at most the allowed number |
| `test_prune_keeps_the_best_cuts_at_a_distance` | pruning keeps the best cuts that differ enough, and treats a set and its complement as one cut |
| `test_searches_report_true_conductance` | the conductance that a search reports is that of the cut it returns, with and without selective refinement |
| `test_network_with_moves_returns_local_optima` | with moves after the network, no single-node move improves the result |
| `test_controls_do_not_use_a_model` | the controls run without a network |
| `test_batched_sweep_equals_sweep` | the batched sweep used on a GPU finds the same cuts as the C++ sweep |
| `test_search_on_gpu` | the search on a GPU reports the true conductance of its cuts |
| `test_stuck_starts_are_local_optima` | the starting cuts of `--stuck` cannot be improved by single-node moves |
| `test_variants` | the ablation networks ignore padding, survive saving and loading, and run on a single graph |
