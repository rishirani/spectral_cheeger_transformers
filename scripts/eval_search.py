"""Compare test-time searches for one model at equal time. Writes the same format as eval_time.py.

On the CPU, several graphs run at once, each on its own core. On a GPU, one at a time.
"""
import os

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import graphs, search
from sct.baselines.metis import metis
from sct.baselines.multistart import multistart
from sct.model import load

DIVERSE = dict(distance=0.05, fresh=0.125)


def no_model(f):
    return lambda g, model, tracker, rng: f(g, tracker, rng)


SEARCHES = {
    "chains 17, refine all": (search.beam_search, {}, None),
    "chains 17": (search.beam_search, {}, (8, 64)),
    "chains 64": (search.beam_search, dict(B=31, M=32), (8, 64)),
    "chains 128": (search.beam_search, dict(B=63, M=64), (8, 64)),
    "beam 17": (search.pruned_beam_search, dict(batch=17), (8, 64)),
    "beam 64": (search.pruned_beam_search, dict(batch=64), (8, 64)),
    "beam 128": (search.pruned_beam_search, dict(batch=128), (8, 64)),
    "diverse beam 17": (search.pruned_beam_search, dict(batch=17, **DIVERSE), (8, 64)),
    "diverse beam 64": (search.pruned_beam_search, dict(batch=64, **DIVERSE), (8, 64)),
    "diverse beam 128": (search.pruned_beam_search, dict(batch=128, **DIVERSE), (8, 64)),
    "diverse beam 64, refined fed back": (search.pruned_beam_search, dict(batch=64, feed_refined=True, **DIVERSE), (8, 64)),
    # the same search without the network, and the classical methods under both refinement rules
    "control: single-node moves": (search.pruned_beam_search, dict(batch=64, step="moves", **DIVERSE), (8, 64)),
    "SCT + moves": (search.pruned_beam_search, dict(batch=64, step="sct+moves", **DIVERSE), (8, 64)),
    # width of the batch and largest perturbation, tuned in the same way with and without the network
    **{f"{name}, {label}": (search.pruned_beam_search, dict(dict(batch=64, step=step, **DIVERSE), **change), (8, 64))
       for name, step in (("SCT + moves", "sct+moves"), ("control: single-node moves", "moves"))
       for label, change in (("width 32", dict(batch=32)), ("width 128", dict(batch=128)), ("width 256", dict(batch=256)), ("radius 0.05", dict(radius=0.05)))},
    "control: no improvement": (search.pruned_beam_search, dict(batch=64, step="none", **DIVERSE), (8, 64)),
    "METIS, refine all": (no_model(metis), {}, None),
    "METIS": (no_model(metis), {}, (8, 64)),
    "multistart, refine all": (no_model(multistart), {}, None),
    "multistart": (no_model(multistart), {}, (8, 64)),
}


def run_graph(job):
    a, family, i, shift = job
    torch.set_num_threads(1)
    model = load(a["weights"], a["device"])
    g = graphs.dataset(a["split"], family, a["n"], i + 1)[i]
    names = a["searches"][shift:] + a["searches"][:shift]
    for name in names if a["device"] != "cpu" else names[:1]:  # start-up is not timed; a GPU compiles for each new shape
        f, options, select = SEARCHES[name]
        f(g, model, search.Tracker(g, 0.5, select=select), np.random.default_rng(0), **options)
    out = []
    for name in names:
        f, options, select = SEARCHES[name]
        t = search.Tracker(g, a["budget"], select=select)
        r = f(g, model, t, np.random.default_rng([i, a["seed"]]), **options)
        out.append(dict(family=family, graph=i, n=g.n, m=len(g.indices) // 2, method=name, best=t.best, trace=t.trace, rounds=r,
                        candidates=t.candidates, distinct=len(t.seen), refined=len(t.seen) - len(t.waiting), seconds=t.time()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--graphs", type=int, default=5, help="per family")
    p.add_argument("--budget", type=float, default=10.0)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--device", default="cpu")
    p.add_argument("--jobs", type=int, default=1, help="graphs at once, CPU only; more than one slows each of them down")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--searches", nargs="+", default=list(SEARCHES)[:11], choices=list(SEARCHES))
    p.add_argument("--out", required=True)
    a = vars(p.parse_args())
    meta = dict(args=a, machine=platform.platform(), torch=torch.__version__, started=time.ctime())
    jobs = [(a, f, i, (i * len(graphs.FAMILIES) + k) % len(a["searches"])) for i in range(a["graphs"]) for k, f in enumerate(graphs.FAMILIES)]
    if a["device"] == "cpu" and a["jobs"] > 1:
        with ProcessPoolExecutor(a["jobs"]) as pool:
            parts = list(pool.map(run_graph, jobs))
    else:
        parts = [run_graph(j) for j in jobs]
    order = {n: k for k, n in enumerate(a["searches"])}
    records = sorted((r for part in parts for r in part), key=lambda r: order[r["method"]])
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(dict(meta=meta, records=records)))


if __name__ == "__main__":
    main()
