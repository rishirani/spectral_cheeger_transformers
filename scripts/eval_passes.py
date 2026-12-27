"""Quality of the searches against the number of network passes, and the effect of the radius of the perturbations.

The number of passes is fixed and not the time, so the machine does not have to be idle.
"""
import os

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import graphs, search
from sct.model import load

DIVERSE = dict(batch=64, distance=0.05, fresh=0.125)
PASSES = {
    "chains 64": (search.beam_search, dict(B=31, M=32)),
    "beam 64": (search.pruned_beam_search, dict(batch=64)),
    "diverse beam 64": (search.pruned_beam_search, DIVERSE),
    "control: single-node moves": (search.pruned_beam_search, dict(step="moves", **DIVERSE)),
}
RADIUS = {f"{'connected' if c else 'scattered'} {r}": (search.pruned_beam_search, dict(radius=r, connected=c, **DIVERSE))
          for c in (True, False) for r in (0.05, 0.1, 0.2, 0.4)}


def run(job):
    a, name, options, rounds, seed, family, i = job
    torch.set_num_threads(1)
    f, options = options
    g = graphs.dataset("val", family, a["n"], i + 1)[i]
    t = search.Tracker(g, float("inf"), select=(8, 64))
    f(g, load(a["weights"]), t, np.random.default_rng([i, seed]), rounds=rounds, **options)
    return dict(family=family, graph=i, seed=seed, method=name, best=t.best, counts=t.counts, passes=64 * rounds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--graphs", type=int, default=5, help="per family")
    p.add_argument("--rounds", type=int, default=100, help="for the comparison of searches")
    p.add_argument("--radius-rounds", type=int, default=10)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", required=True, help="folder")
    a = vars(p.parse_args())
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    where = [(f, i) for f in graphs.FAMILIES for i in range(a["graphs"])]
    jobs = {"passes": [(a, k, v, a["rounds"], 1, *w) for k, v in PASSES.items() for w in where],
            "radius": [(a, k, v, a["radius_rounds"], s, *w) for s in (1, 2, 3) for k, v in RADIUS.items() for w in where]}
    with ProcessPoolExecutor(a["jobs"]) as pool:
        for name, js in jobs.items():
            records = list(pool.map(run, js))
            (out / f"{name}.json").write_text(json.dumps(dict(meta=dict(args=a), records=records)))
            for m in dict.fromkeys(r["method"] for r in records):
                print(name, m, np.mean([r["best"] for r in records if r["method"] == m]))


if __name__ == "__main__":
    main()
