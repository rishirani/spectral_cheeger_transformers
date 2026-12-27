"""How often does one step improve a cut on which greedy single-node moves are stuck?

Stuck cuts are the beam of a short greedy ILS run, so they are the cuts that the search has to improve in practice.
Each step gets the same stuck cuts and the same perturbations. Writes one record per graph and step.
"""
import os

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import cuts, graphs, search
from sct.model import load
from sct.spectral import modes, random_combination


def stuck_cuts(g, V, rng, count, distance=0.05):
    """Cuts that no single-node move improves: from random starts, then two rounds of perturbations and moves."""
    pool = []
    for _ in range(2 * count):
        phi, x = cuts.moves(g, cuts.sweep(g, random_combination(V, rng))[1])
        pool.append((phi, x, None))
    for _ in range(2):
        pool = search.prune(pool, count, distance * g.n)
        for _, x, _ in list(pool):
            for _ in range(3):
                phi, y = cuts.moves(g, cuts.perturb(g, x, 0.2 * g.n, rng))
                pool.append((phi, y, None))
    return search.prune(pool, count, distance * g.n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="label=path")
    p.add_argument("--n", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--graphs", type=int, default=5, help="per family")
    p.add_argument("--cuts", type=int, default=16, help="stuck cuts per graph")
    p.add_argument("--tries", type=int, default=8, help="perturbations of each stuck cut")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    models = {label: load(path, a.device) for label, path in (w.split("=", 1) for w in a.weights)}
    records = []
    for n in a.n:
        for f in graphs.FAMILIES:
            for i, g in enumerate(graphs.dataset("val", f, n, a.graphs)):
                rng = np.random.default_rng([i, 5])
                lam, V = modes(g, 24)
                stuck = stuck_cuts(g, V, rng, a.cuts)
                base = np.array([phi for phi, _, _ in stuck])
                moved = [[cuts.perturb(g, x, 0.2 * g.n, rng) for _ in range(a.tries)] for _, x, _ in stuck]
                flat = [y for ys in moved for y in ys]

                def record(name, phi, seconds):
                    """phi: (stuck cuts, tries)"""
                    phi = np.reshape(phi, (len(stuck), -1))
                    gain = np.maximum(0, 1 - phi / base[:, None])
                    records.append(dict(family=f, graph=i, n=n, step=name, tries=phi.size, seconds=seconds, base=base.tolist(),
                                        success=float((gain > 1e-9).mean()), escaped=float((gain > 1e-9).any(1).mean()),
                                        gain=float(gain.mean()), phi=phi.tolist()))

                t = time.perf_counter()
                phi = [cuts.moves(g, y)[0] for y in flat]
                record("perturb, moves", phi, time.perf_counter() - t)
                for label, model in models.items():
                    net = search.Bound(model, g, lam, V)
                    net.start(np.stack([2.0 * flat[0] - 1]), g)()  # start-up is not timed
                    for name, inputs in (("perturb, SCT", flat), ("SCT", [x for _, x, _ in stuck])):
                        tokens = 2.0 * np.stack(inputs) - 1
                        t = time.perf_counter()
                        raw, swept, _ = net.start(tokens, g)()
                        middle = time.perf_counter() - t
                        t = time.perf_counter()
                        after = [cuts.moves(g, x)[0] for x in swept]
                        record(f"{name} ({label})", raw, middle)
                        record(f"{name}, moves ({label})", after, middle + time.perf_counter() - t)
        for name in dict.fromkeys(r["step"] for r in records):
            rs = [r for r in records if r["n"] == n and r["step"] == name]
            tries, sec = sum(r["tries"] for r in rs), sum(r["seconds"] for r in rs)
            s = np.mean([r["success"] for r in rs])
            print(f"n={n:6d} {name:40s} success/try {100 * s:6.2f}%  stuck cuts escaped {100 * np.mean([r['escaped'] for r in rs]):5.1f}%  "
                  f"ms/try {1000 * sec / tries:6.2f}  successes/s {s * tries / sec:7.2f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(meta=dict(args=vars(a), machine=platform.platform(), torch=torch.__version__, started=time.ctime()), records=records)))


if __name__ == "__main__":
    main()
