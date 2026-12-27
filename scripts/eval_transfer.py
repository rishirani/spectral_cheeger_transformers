"""Apply the same weights to test graphs of several sizes, next to classical baselines.

With --device mps or cuda, only the beam search with SCT runs. On the CPU, every method runs on one core, and METIS and
the search without the network also run on all cores. One graph at a time, on an otherwise idle machine.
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
from sct import cuts, graphs, search
from sct.baselines.metis import metis
from sct.baselines.multistart import multistart
from sct.baselines.parallel import on_all_cores
from sct.model import load
from sct.spectral import modes

BEAM = dict(batch=128, distance=0.05, fresh=0.125)
ILS = dict(BEAM, batch=32)  # the best width without the network; both were tuned in experiments/model_choice
SELECT = (8, 64)


class AtLeastOne(search.Tracker):
    """Like Tracker, but the first cut counts even if it takes longer than the budget."""

    def __init__(self, g, budget, **k):
        super().__init__(g, budget, **k)
        self.limit = budget

    def running(self):
        self.budget = np.inf if np.isinf(self.best) else max(self.limit, self.trace[0][0])
        return np.isinf(self.best) or self.time() < self.limit


def run_graph(job):
    a, family, i = job
    torch.set_num_threads(1)
    g = graphs.sample(family, a["n"], np.random.default_rng([graphs.SPLITS[a["split"]], graphs.FAMILIES.index(family), a["n"], i]))  # as in dataset()
    gpu = a["device"] != "cpu"
    models = {label: load(path, a["device"]) for label, path in (w.split("=", 1) for w in a["weights"])}
    first = next(iter(models.values()))
    for model in models.values() if gpu else [first]:  # start-up is not timed
        search.pruned_beam_search(g, model, search.Tracker(g, 0.5, select=SELECT), np.random.default_rng(0), **BEAM)
    out = []

    def record(method, best, seconds, **k):
        out.append(dict(family=family, graph=i, n=g.n, m=len(g.indices) // 2, method=method, best=float(best), seconds=seconds, **k))

    def beam(model, step):
        return lambda t, rng: search.pruned_beam_search(g, model, t, rng, step=step, **(ILS if step == "moves" else BEAM))

    def run(runs):
        """In an order that changes from graph to graph."""
        names = list(runs)
        shift = (i * len(graphs.FAMILIES) + graphs.FAMILIES.index(family)) % len(names)
        for name in names[shift:] + names[:shift]:
            t = search.Tracker(g, a["budget"], select=SELECT)
            rounds = runs[name](t, np.random.default_rng([i, a["seed"]]))
            record(name, t.best, t.time(), trace=t.trace, rounds=rounds, candidates=t.candidates)

    def name(spec):
        label, step = spec.split(":")
        return f"{label}, beam{' + moves' * (step == 'sct+moves')}{' (GPU)' * gpu}", beam(models[label], step)

    networks = dict(name(spec) for spec in a["beams"])
    if gpu:
        run(networks)
        return out

    start = time.perf_counter()
    lam, V = modes(g, first.config["modes"])
    phi, x = cuts.sweep(g, V[:, 0])
    eigen = time.perf_counter() - start
    record("spectral cut", phi, eigen)
    for label, model in models.items():
        for passes in (1, 10):
            start = time.perf_counter()
            best = search.refine_passes(g, model, x, passes, lam, V)[0]
            record(f"{label}, {passes} pass{'es' * (passes > 1)}", best, eigen + time.perf_counter() - start)
            if model is first and passes == 10:
                short = out[-1]["seconds"]
    t = AtLeastOne(g, short)
    metis(g, t, np.random.default_rng([i, 0]))
    record("METIS + MQI, time of 10 passes", t.best, t.trace[-1][0], limit=short)

    run({
        **networks,
        "control: single-node moves, beam": beam(None, "moves"),
        "control: no improvement, beam": beam(None, "none"),
        "METIS + MQI": lambda t, rng: metis(g, t, rng),
        "spectral multistart": lambda t, rng: multistart(g, t, rng),
    })
    for name, f in (("METIS + MQI", lambda g, t, rng: metis(g, t, rng)),
                    ("control: single-node moves, beam", lambda g, t, rng: search.pruned_beam_search(g, None, t, rng, step="moves", **ILS))):
        trace, candidates, _ = on_all_cores(f, g, a["budget"], a["cores"], [i, a["seed"]], select=SELECT)
        record(f"{name} (all cores)", trace[-1][1], a["budget"], trace=trace, candidates=candidates, cores=a["cores"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="label=path; the first model sets the time of the short METIS run")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--budget", type=float, required=True, help="seconds for each search")
    p.add_argument("--graphs", type=int, default=10, help="per family")
    p.add_argument("--first", type=int, default=40, help="index of the first graph; test graphs 0 to 39 were used in earlier runs")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--beams", nargs="+", required=True, help="label:step for each beam search with SCT; step is sct, or sct+moves for single-node moves after each pass")
    p.add_argument("--cores", type=int, default=os.cpu_count(), help="for the methods that run on all cores")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1, help="graphs at once, CPU only; more than one slows each of them down")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = vars(p.parse_args())
    meta = dict(args=a, machine=platform.platform(), torch=torch.__version__, started=time.ctime())
    jobs = [(a, f, i) for i in range(a["first"], a["first"] + a["graphs"]) for f in graphs.FAMILIES]
    if a["device"] == "cpu":
        with ProcessPoolExecutor(a["jobs"]) as pool:
            records = [r for part in pool.map(run_graph, jobs) for r in part]
    else:
        records = [r for j in jobs for r in run_graph(j)]
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(dict(meta=meta, records=records)))
    ref = {}
    for r in records:
        ref[r["family"], r["graph"]] = min(ref.get((r["family"], r["graph"]), np.inf), r["best"])
    for m in dict.fromkeys(r["method"] for r in records):
        rs = [r for r in records if r["method"] == m]
        print(f"{m:36s} excess {np.mean([100 * (r['best'] / ref[r['family'], r['graph']] - 1) for r in rs]):6.2f}%   median time {np.median([r['seconds'] for r in rs]):.3f} s")


if __name__ == "__main__":
    main()
