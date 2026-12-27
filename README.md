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
model = load("weights/sct_shared_c16_n100_seed0.pt")    # masked attention, trained on graphs with 100 nodes
tracker = search.Tracker(g, budget=5.0, select=(8, 64)) # seconds, and which cuts to refine
search.pruned_beam_search(g, model, tracker, np.random.default_rng(0), distance=0.05, fresh=0.125)
print(tracker.best, tracker.cut)                        # conductance, and the cut as a 0/1 array
```

## State of the results

All results are preliminary: one training seed per model. On test graphs, SCT with a diverse beam search and weights trained on 100 nodes

- finds better cuts on average than METIS + MQI and spectral multistart in the same time on graphs with 1,000 nodes, on a GPU and on one CPU core;
- finds worse cuts than METIS + MQI on graphs with 10,000 nodes.

At both sizes, the same search does better still when single-node moves replace the network. See [experiments/transfer/](experiments/transfer/) and [experiments/control/](experiments/control/).
