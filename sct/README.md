# sct: the library

| File | Contents | In the paper |
|---|---|---|
| `graphs.py` | the five graph families, and fixed train, validation and test sets | Appendix, "Experimental details" |
| `spectral.py` | the low modes of `L v = lambda D v` | "Spectral Cheeger Transformer", tokens |
| `model.py` | the network, in three forms (below) | "Spectral Cheeger Transformer" and "Modal masking and autoregressive inference" |
| `loss.py` | the expected-normalized-cut loss | "The training loss is nearly exact" |
| `cuts.py` | Python interface to the C++ routines in [csrc/](../csrc/) | |
| `search.py` | the test-time searches (chains and pruned beams), and the tracker that times every method and selects cuts to refine | Algorithm 1 |
| `variants.py` | the networks of the ablations | "Ablations", parts of the network |
| `networks.py` | downloads the real networks and turns them into graphs | "Neural baselines and real networks" |
| `baselines/` | METIS restarts, spectral multistart, and a way to run either on several cores | "Experiments", baselines |

## The three forms of the network

The tokens are the current cut and the K modes. The forms have the same parameters and differ in what the modes see and what a pass starts from.

| Form | `SCT(...)` | Modes attend to the cut | Each pass starts from |
|---|---|---|---|
| full attention | default | yes | the true modes |
| masked | `shared=True` | no | the true modes |
| modes fed back | `carry=True` | yes | the modes that the last pass returned |

In the masked form the modes do not depend on the cut, so their keys and values are computed once per graph (`SCT.context`) and reused for every cut and every pass (`Layer.cut_step`).

## Conventions

- A cut is an `int8` array with entries 0 and 1. As a token for the network it has entries -1 and 1, or values in between.
- `pi` is degree divided by total degree. Modes are scaled so that `sum(pi * v**2) == 1`.
- Graphs are simple, connected, unweighted and stored in CSR form.
- The seed of every validation and test graph is fixed by its split, family, size and position.
