# Ablations of the network

**Question.** Which parts of SCT matter for how well one network, without any search, improves a cut?

**Setup.** Every row is trained on graphs with 100 nodes, with the same number of steps, graphs per step and learning rate, and three training seeds. One component changes at a time:

| Row | Change | Code |
|---|---|---|
| `default` | none: masked, 16 channels, 24 modes, 10 passes in training | `sct/model.py` |
| `node_tied` | weights tied to node positions, nodes sorted by the second eigenvector | `sct/variants.py` |
| `node_wise` | every node processed alone, no attention | `sct/variants.py` |
| `mixer` | a learned linear map between modes in place of attention, no cut token | `sct/variants.py` |
| `softmax` | softmax attention | `sct/variants.py` |
| `channels32` | 32 channels | option of `train.py` |
| `modes8`, `modes48` | 8 or 48 modes | option of `train.py` |
| `passes1` | trained with one pass, tested with ten | option of `train.py` |

The first four do not keep the sign symmetry by construction, so they are trained with random signs of the modes.

**Test.** 1 and 10 passes from the spectral cut on 100 test graphs with 100 nodes that no other experiment uses (index 70 to 89 of each family). The reference is the best cut of any row or of METIS + MQI in one second. The time is for one pass of 64 cuts of one graph, without the setup per graph. It says nothing about the mixer, which does all its work in the setup. The two other [attention forms](../attention_forms/) are evaluated on the same graphs.

**Run.** `sh experiments/ablations/run.sh`. Finished models are skipped. Models go to `weights/ablations/`, results to `results/ablations/ablations.json`.

**Findings.** Mean excess conductance over the reference in percent, over 100 graphs and three training seeds (in brackets: lowest and highest seed). The spectral cut that every row starts from is at 4.51.

| Row | 1 pass | 10 passes |
|---|---|---|
| `default` | 2.85 | **1.46** (1.42 to 1.55) |
| `node_tied` | 4.34 | 4.28 (4.16 to 4.50) |
| `node_wise` | 4.01 | 3.83 (3.65 to 4.00) |
| `mixer` | 2.35 | 2.35 (2.34 to 2.35) |
| `softmax` | 3.26 | 2.17 (1.85 to 2.34) |
| `channels32` | 3.04 | 1.52 (1.33 to 1.70) |
| `modes8` | 3.05 | 1.87 (1.78 to 2.01) |
| `modes48` | 2.75 | 1.53 (1.35 to 1.75) |
| `passes1` | 2.12 | 1.72 (1.65 to 1.77) |

- Attention over modes matters most: without it (`node_wise`), or with weights tied to node positions, the network hardly improves the spectral cut.
- Reading the current cut makes further passes useful. The mixer ignores the cut. It is better than the default after one pass, but cannot improve after that.
- Softmax attention is worse than the default in every seed.
- 24 modes are better than 8 in every seed. 48 modes or 32 channels bring no clear gain at this size.
- Training with ten passes gives better cuts after ten passes. Training with one pass gives better cuts after one.

**Limits.** Small graphs, and no search: the table says how good a network is per pass, not how good the search with it is.
