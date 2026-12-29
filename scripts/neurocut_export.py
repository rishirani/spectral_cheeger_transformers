"""Write our training, validation and test graphs in the format of the NeuroCUT code.

Usage: python scripts/neurocut_export.py <data folder of the NeuroCUT code>/sct
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import graphs
from sct.networks import network

TEST = ("Power grid", "Collaboration network", "Finite-element mesh")  # test_set/1, 2, 3


def put(folder, g):
    folder.mkdir(parents=True, exist_ok=True)
    u, v = np.repeat(np.arange(g.n), g.deg), g.indices
    np.savetxt(folder / "graph.txt", np.stack([u[u < v], v[u < v]], 1), fmt="%d")
    (folder / "graph_stats.txt").write_text(json.dumps(dict(num_nodes=int(g.n), num_edges=len(v) // 2, num_cuts=2)))


def main():
    out = Path(sys.argv[1])
    rng = np.random.default_rng([graphs.SPLITS["train"], 2310])
    for i in range(25):
        put(out / "train_set" / str(i + 1), graphs.sample(graphs.FAMILIES[i % 5], 100, rng))
    val = [g for f in graphs.FAMILIES for g in graphs.dataset("val", f, 100, 2)]
    for i, g in enumerate(val):
        put(out / "val_set" / str(i + 1), g)
    for i, name in enumerate(TEST):
        put(out / "test_set" / str(i + 1), network(name))


if __name__ == "__main__":
    main()
