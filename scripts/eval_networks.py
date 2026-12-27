"""Search for low-conductance cuts of real networks with a time limit.

Every method runs alone, one after another, and is timed from the raw graph. With --device mps or cuda, only SCT runs.
Use an otherwise idle machine.
"""
import os

for k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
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
from sct import cuts, search
from sct.baselines.metis import metis
from sct.baselines.multistart import multistart
from sct.baselines.parallel import on_all_cores
from sct.model import load
from sct.networks import NETWORKS, network
from sct.spectral import modes

BEAM = dict(batch=128, distance=0.05, fresh=0.125)
ILS = dict(BEAM, batch=32)  # the best width without the network; both were tuned in experiments/model_choice
SELECT = (8, 64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="label=path")
    p.add_argument("--networks", nargs="+", default=list(NETWORKS), choices=list(NETWORKS))
    p.add_argument("--budget", type=float, default=60, help="seconds for each search")
    p.add_argument("--seeds", type=int, default=3, help="search seeds")
    p.add_argument("--steps", nargs="+", default=["sct"], choices=["sct", "sct+moves"])
    p.add_argument("--cores", type=int, default=os.cpu_count(), help="for METIS on all cores")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = vars(p.parse_args())
    torch.set_num_threads(1)
    gpu = a["device"] != "cpu"
    where = " (GPU)" if gpu else ""
    records = []
    meta = dict(args=a, machine=platform.platform(), torch=torch.__version__, started=time.ctime())
    for name in a["networks"]:
        g = network(name)

        def record(method, best, seconds, cut, **k):
            size = float(min(g.deg[cut == 1].sum(), g.deg[cut != 1].sum()) / g.deg.sum())
            records.append(dict(network=name, n=g.n, m=len(g.indices) // 2, method=method, best=float(best), seconds=seconds, volume_share=size, **k))
            print(f"{name:24s} {method:42s} {best:.6f}  smaller side {size:.3f}  {seconds:.1f} s", flush=True)

        runs = {}
        for label, path in (w.split("=", 1) for w in a["weights"]):
            model = load(path, a["device"])
            search.pruned_beam_search(g, model, search.Tracker(g, 0.5, select=SELECT), np.random.default_rng(0), **BEAM)  # start-up is not timed
            for step in a["steps"]:
                runs[f"{label}, beam{' + moves' * (step == 'sct+moves')}{where}"] = lambda t, rng, model=model, step=step: search.pruned_beam_search(g, model, t, rng, step=step, **BEAM)
        if not gpu:
            start = time.perf_counter()
            lam, V = modes(g, 24)
            phi, x = cuts.sweep(g, V[:, 0])
            record("spectral cut", phi, time.perf_counter() - start, x)
            runs["control: single-node moves, beam"] = lambda t, rng: search.pruned_beam_search(g, None, t, rng, step="moves", **ILS)
            runs["METIS + MQI"] = lambda t, rng: metis(g, t, rng)
            runs["spectral multistart"] = lambda t, rng: multistart(g, t, rng)
        for seed in range(1, a["seeds"] + 1):
            names = list(runs)
            for method in names[seed % len(names):] + names[: seed % len(names)]:
                t = search.Tracker(g, a["budget"], select=SELECT)
                runs[method](t, np.random.default_rng([0, seed]))
                if np.isinf(t.best):
                    print(f"{name:24s} {method:42s} no cut within the limit", flush=True)
                    continue
                record(method, t.best, t.time(), t.cut, seed=seed, trace=t.trace, candidates=t.candidates)
            if not gpu:
                trace, candidates, cut = on_all_cores(lambda g, t, rng: metis(g, t, rng), g, a["budget"], a["cores"], [0, seed], select=SELECT)
                record(f"METIS + MQI, {a['cores']} cores", trace[-1][1], a["budget"], cut, seed=seed, trace=trace, candidates=candidates)
        Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(a["out"]).write_text(json.dumps(dict(meta=meta, records=records)))


if __name__ == "__main__":
    main()
