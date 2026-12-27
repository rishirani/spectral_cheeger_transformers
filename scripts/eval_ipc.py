"""Compare MQI with IPC, the authors' code, as refinements of the same METIS cuts: conductance and time per cut.

Both look for the subset of the smaller side with the lowest conductance. The code of IPC is not part of this
repository. Get it from github.com/hochbaumGroup/Incremental-parametric-HPF-for-conductance_star-v2, compile it, and
pass the path of the executable. Its time excludes reading the graph from a file.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pymetis

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import cuts, graphs
from sct.baselines.metis import UFACTORS


def ipc(binary, g, x, folder):
    """Refines the smaller side of x. Returns (conductance, cut, seconds)."""
    if 2 * g.deg[x > 0].sum() > g.deg.sum():
        x = 1 - x
    part, out = folder / "part", folder / "out"
    part.write_text("\n".join(map(str, x)) + "\n")
    text = subprocess.run([binary, folder / "graph", part, "--dumpSourceSet", out], capture_output=True, text=True, check=True).stdout
    seconds = sum(float(re.search(rf"{k} : ([\d.]+)", text)[1]) for k in ("initialization time", "Incremental cut time"))
    y = np.array(out.read_text().split(), np.int8)
    return cuts.conductance(g, y), y, seconds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--n", type=int, nargs="+", default=[1000, 10000])
    p.add_argument("--graphs", type=int, default=2, help="per family")
    p.add_argument("--cuts", type=int, default=10, help="METIS cuts per graph")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    records = []
    for n in a.n:
        for f in graphs.FAMILIES:
            for i, g in enumerate(graphs.dataset("val", f, n, a.graphs)):
                with tempfile.TemporaryDirectory() as t:
                    rng, folder = np.random.default_rng([i, 7]), Path(t)
                    rows = (f"{g.deg[u]} " + " ".join(str(v + 1) for v in g.indices[g.indptr[u]: g.indptr[u + 1]]) for u in range(g.n))
                    (folder / "graph").write_text(f"{g.n} {len(g.indices) // 2} 10\n" + "\n".join(rows) + "\n")
                    for _ in range(a.cuts):
                        target = rng.uniform(0.08, 0.5)
                        opt = pymetis.Options(seed=int(rng.integers(2**31 - 1)), ufactor=int(rng.choice(UFACTORS)))
                        x = np.asarray(pymetis.part_graph(2, xadj=g.indptr, adjncy=g.indices, vweights=g.deg, tpwgts=[target, 1 - target],
                                                          recursive=True, options=opt)[1], np.int8)
                        start = time.perf_counter()
                        phi, _ = cuts.mqi(g, x)
                        s = time.perf_counter() - start
                        psi, _, r = ipc(a.binary, g, x, folder)
                        records.append(dict(family=f, graph=i, n=n, metis=cuts.conductance(g, x), mqi=phi, ipc=psi, mqi_seconds=s, ipc_seconds=r))
        rs = [r for r in records if r["n"] == n]
        d = np.array([r["ipc"] / r["mqi"] - 1 for r in rs])
        print(f"n={n}: {len(rs)} cuts, IPC lower/same/higher {(d < -1e-6).sum()}/{(abs(d) <= 1e-6).sum()}/{(d > 1e-6).sum()}, largest gap {abs(d).max():.1e}, "
              f"mean ms MQI {1e3 * np.mean([r['mqi_seconds'] for r in rs]):.2f} IPC {1e3 * np.mean([r['ipc_seconds'] for r in rs]):.2f}, "
              f"median ms MQI {1e3 * np.median([r['mqi_seconds'] for r in rs]):.2f} IPC {1e3 * np.median([r['ipc_seconds'] for r in rs]):.2f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(args=vars(a), records=records)))


if __name__ == "__main__":
    main()
