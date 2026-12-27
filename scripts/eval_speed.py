"""Time one round of network passes for each form of attention, without sweeps or refinement."""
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
from sct import graphs
from sct.model import load
from sct.search import Bound
from sct.spectral import modes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", nargs="+", required=True, help="label=path")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--cuts", type=int, default=64, help="cuts per round")
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    g = graphs.dataset("val", "many_blocks", a.n, 1)[0]
    records = []
    for device in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else ["cuda"] if torch.cuda.is_available() else []):
        for item in a.weights:
            label, path = item.split("=", 1)
            model = load(path, device)
            lam, V = modes(g, model.config["modes"])
            s = np.sign(np.random.default_rng(0).standard_normal((a.cuts, g.n)))
            net, t = Bound(model, g, lam, V), []
            for i in range(a.repeats + 3):
                start = time.perf_counter()
                net(s, keep=a.cuts)  # returns arrays on the CPU, so the device has finished
                t.append(1000 * (time.perf_counter() - start))
            records.append(dict(form=label, device=device, cuts=a.cuts, n=g.n, median_ms=float(np.median(t[3:])), ms=t[3:]))
            print(device, label, round(records[-1]["median_ms"], 1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(meta=dict(args=vars(a), machine=platform.platform(), torch=torch.__version__), records=records)))


if __name__ == "__main__":
    main()
