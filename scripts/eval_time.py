"""Quality against wall-clock time on one CPU core (and SCT on a GPU as a separate curve).

Run on an idle machine: python scripts/eval_time.py --weights weights/sct_full_c16_n100_seed0.pt
Every candidate of every method gets the same refinement. Times include eigenvectors.
"""
import os

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"  # before numpy and torch are loaded

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import graphs, search
from sct.baselines.metis import metis
from sct.baselines.multistart import multistart
from sct.model import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", default=["weights/sct_full_c16_n100_seed0.pt"], help="path, or label=path for several models")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--graphs", type=int, default=10, help="per family")
    p.add_argument("--budget", type=float, default=10.0, help="seconds per method and graph")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--gpu", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "")
    p.add_argument("--out", default="results/time_n1000/time_n1000.json")
    a = p.parse_args()
    torch.set_num_threads(1)

    runs = {
        "METIS + MQI": metis,
        "Spectral multistart": multistart,
    }
    for w in a.weights:
        label, path = w.split("=", 1) if "=" in w else ("SCT", w)
        for device in ["cpu"] + [a.gpu] * bool(a.gpu):
            runs[f"{label} ({'CPU' if device == 'cpu' else 'GPU'})"] = (
                lambda g, t, rng, model=load(path, device): search.beam_search(g, model, t, rng))

    warm = graphs.dataset("val", "geometric", a.n, 1)[0]
    for f in runs.values():  # library start-up is not timed
        f(warm, search.Tracker(warm, 0.5), np.random.default_rng(0))

    records, names = [], list(runs)
    meta = dict(args=vars(a), machine=platform.platform(), processor=platform.processor(), torch=torch.__version__, started=time.ctime())
    for i in range(a.graphs):  # families and methods are interleaved, so that slow drift affects all of them
        for f in graphs.FAMILIES:
            g = graphs.dataset(a.split, f, a.n, i + 1)[i]
            shift = len(records) // len(names) % len(names)  # rotate the order
            for name in names[shift:] + names[:shift]:
                t = search.Tracker(g, a.budget)
                rounds = runs[name](g, t, np.random.default_rng([i, 1]))
                records.append(dict(family=f, graph=i, n=g.n, m=len(g.indices) // 2, method=name, best=t.best, trace=t.trace,
                                    rounds=rounds, candidates=t.candidates, distinct=len(t.seen), seconds=t.time()))
            last = records[-len(names):]
            ref = min(r["best"] for r in last)
            print(f"{i} {f:13s}", {r["method"]: f"{100 * (r['best'] / ref - 1):.2f}%" for r in sorted(last, key=lambda r: names.index(r["method"]))}, flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(dict(meta=meta, records=records)))


if __name__ == "__main__":
    main()
