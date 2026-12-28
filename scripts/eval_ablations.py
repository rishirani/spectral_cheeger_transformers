"""Compare small networks trained at 100 nodes without any search: passes from the spectral cut of unused test graphs."""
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
from sct.model import load
from sct.spectral import modes

ROWS = {"default": "weights/sct_shared_c16_n100", **{v: f"weights/ablations/{v}" for v in (
    "node_tied", "node_wise", "mixer", "softmax", "channels32", "modes8", "modes48", "passes1")}}
FORMS = {"full": "weights/sct_full_c16_n100", "carry": "weights/sct_carry_c16_n100"}  # the attention forms; the masked one is the default


def run_graph(job):
    """The best cut after 1 and after 10 passes for every model, and a reference cut from METIS."""
    models, family, i, n = job
    torch.set_num_threads(1)
    g = graphs.sample(family, n, np.random.default_rng([graphs.SPLITS["test"], graphs.FAMILIES.index(family), n, i]))
    t = search.Tracker(g, 1.0)
    metis(g, t, np.random.default_rng(0))
    lam, V = modes(g, 48)
    phi, x = cuts.sweep(g, V[:, 0])
    out = [dict(row="METIS + MQI, 1 s", best=float(t.best)), dict(row="spectral cut", best=float(phi))]
    for row, seed, path in models:
        model = load(path)
        k = model.config["modes"]
        for passes in (1, 10):
            out.append(dict(row=row, seed=seed, passes=passes, best=float(search.refine_passes(g, model, x, passes, lam[:k], V[:, :k])[0])))
    return [dict(r, family=family, graph=i) for r in out]


def pass_time(path, device, n, batch=64, repeats=30):
    """Median milliseconds for one pass of `batch` cuts of one graph. The setup per graph is not included."""
    torch.set_num_threads(1)
    g = graphs.dataset("val", "many_blocks", n, 1)[0]
    model = load(path, device)
    net = search.Bound(model, g, *modes(g, model.config["modes"]))
    s, t = np.sign(np.random.default_rng(0).standard_normal((batch, g.n))), []
    for _ in range(repeats + 5):
        start = time.perf_counter()
        net(s, keep=batch)
        t.append(1000 * (time.perf_counter() - start))
    return float(np.median(t[5:]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--first", type=int, default=70, help="index of the first test graph; earlier ones were used in other experiments")
    p.add_argument("--graphs", type=int, default=20, help="per family")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    paths = {(row, s): f"{stem}_seed{s}.pt" for row, stem in {**ROWS, **FORMS}.items() for s in range(a.seeds)}
    models = [(row, s, path) for (row, s), path in paths.items() if Path(path).exists()]
    print("missing:", [path for path in paths.values() if not Path(path).exists()])
    gpu = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    info = {}
    for row, s, path in models:
        if row not in info:
            info[row] = dict(parameters=sum(w.numel() for w in load(path).parameters()), ms={d: pass_time(path, d, a.n) for d in ("cpu", gpu) if d})
    with ProcessPoolExecutor(a.jobs) as pool:
        records = [r for part in pool.map(run_graph, [(models, f, i, a.n) for f in graphs.FAMILIES for i in range(a.first, a.first + a.graphs)]) for r in part]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(meta=dict(args=vars(a), machine=platform.platform(), torch=torch.__version__), rows=info, records=records)))
    ref = {}
    for r in records:
        ref[r["family"], r["graph"]] = min(ref.get((r["family"], r["graph"]), np.inf), r["best"])
    excess = lambda row, s=None, k=None: np.mean([100 * (r["best"] / ref[r["family"], r["graph"]] - 1) for r in records
                                                  if r["row"] == row and r.get("seed") == s and r.get("passes") == k])
    print(f"spectral cut {excess('spectral cut'):.2f}%   METIS + MQI {excess('METIS + MQI, 1 s'):.2f}%")
    for row, i in info.items():
        by = {k: [round(float(excess(row, s, k)), 2) for r, s, _ in models if r == row] for k in (1, 10)}
        print(f"{row:11s} {i['parameters']:7,d} parameters   10 passes: mean {np.mean(by[10]):5.2f}%  seeds {by[10]}   1 pass {by[1]}   ms per pass of 64 cuts {i['ms']}")


if __name__ == "__main__":
    main()
