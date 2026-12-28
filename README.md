# Spectral Cheeger Transformers

Code, trained weights and experiment results for *Spectral Cheeger Transformers: Size-Agnostic Attention over Laplacian Modes for Low-Conductance Cuts*.

The Spectral Cheeger Transformer (SCT) looks for graph cuts of low conductance: few edges between the two sides, relative to the size of the smaller side. It attends over Laplacian eigenvectors (the *modes*) and a token that holds the current cut, and returns a better cut that can be fed back in. Its weights are shared by all nodes, so a model trained on small graphs runs on graphs of any size.

## Where to start

| If you want to | Go to |
|---|---|
| see what each experiment asks and what it found | [experiments/](experiments/) |
| see how the code maps to the paper | [sct/](sct/) |
| train a model or run an evaluation | [scripts/](scripts/) |
| use a trained model | [weights/](weights/) |
| read the raw results | [results/](results/) |
| check the implementation | [tests/](tests/) |

## Setup

Needs Python 3.11 or later and a C++17 compiler. The cut routines in [csrc/](csrc/) are compiled on first use.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

Run all commands from the top folder of the repository.

## Example

```python
import numpy as np
from sct import graphs, search
from sct.model import load

g = graphs.dataset("val", "geometric", 1000, 1)[0]      # one graph with 1,000 nodes
model = load("weights/sct_shared_c16_n1000_seed0.pt")   # the final model, trained on graphs with 1,000 nodes
tracker = search.Tracker(g, budget=5.0, select=(8, 64)) # seconds, and which cuts to refine
search.pruned_beam_search(g, model, tracker, np.random.default_rng(0), batch=128, distance=0.05, fresh=0.125, step="sct+moves")
print(tracker.best, tracker.cut)                        # conductance, and the cut as a 0/1 array
```

## Main results

Mean excess conductance in percent over the best known cut, on 50 test graphs per size. Lower is better. All methods get the same time. SCT on the GPU is the mean over five training seeds, with the range.

| Method | 1,000 nodes, 10 s | 10,000 nodes, 60 s |
|---|---|---|
| **SCT, GPU** | 0.55 (0.39 to 0.69) | **0.31** (0.25 to 0.40) |
| SCT, one CPU core, first seed only | 0.51 | 0.34 |
| METIS + MQI, ten CPU cores | 1.02 | 2.02 |
| Spectral multistart, one CPU core | 1.22 | 4.18 |
| Same search without the network (greedy ILS), ten CPU cores | **0.04** | 0.92 |

The gain over METIS is largest on graphs with many communities, and METIS is slightly better on graphs with two, and on geometric graphs at 10,000 nodes. The network pays off at 10,000 nodes: at 1,000, the same search with greedy moves alone is as good or better. See [experiments/transfer/](experiments/transfer/) for all methods and [experiments/seeds/](experiments/seeds/) for the training seeds.
