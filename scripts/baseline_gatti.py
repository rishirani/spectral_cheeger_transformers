"""Train the model of Gatti et al. (2021) on the same graph families as SCT.

The networks and losses are the authors' own. Their code has no license, so it is not part of this repository: the
class and function definitions are read from a downloaded copy of training.py (see experiments/neural). Only the training
graphs change. As in their code: Adam with learning rate 1e-4, one update per five graphs, first the embedding module,
then the partitioning module on the output of the first. Runs in its own environment, requirements-baselines.txt.

With --evaluate, the trained model searches for cuts of test graphs or real networks. Its input is random, so it can be
run again and again. Each output is swept and refined by the same rule as for every other method, until the time is up.
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_cluster import graclus_cluster
from torch_geometric.nn import SAGEConv, avg_pool
from torch_geometric.utils import degree, get_laplacian

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import cuts, graphs, search


def graclus(edge_index, num_nodes):
    """As torch_geometric.nn.graclus in the versions that the authors used."""
    return graclus_cluster(edge_index[0], edge_index[1], None, num_nodes)


def definitions(file):
    """The classes and functions of the authors' script, without running its training."""
    tree = ast.parse(Path(file).read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
    space = dict(torch=torch, nn=nn, np=np, SAGEConv=SAGEConv, avg_pool=avg_pool, graclus=graclus, Batch=Batch, degree=degree,
                 get_laplacian=get_laplacian, device="cpu")
    exec(compile(tree, str(file), "exec"), space)
    return space


def to_batch(g):
    u = np.repeat(np.arange(g.n), g.deg)
    return Batch(x=torch.randn(g.n, 2), edge_index=torch.tensor(np.stack([u, g.indices]).astype(np.int64)), batch=torch.zeros(g.n, dtype=torch.long))


def embed(f, b):
    """The approximate second eigenvector, scaled as in the authors' code, as the feature of the partitioning module."""
    with torch.no_grad():
        x = f(b)[:, 1:]
    b.x = (x - x.mean()) * b.num_nodes**0.5
    return b


def predict(f, h, g):
    """Conductances of the cut that the model returns and of the best sweep of its output."""
    with torch.no_grad():
        y = h(embed(f, to_batch(g)))[:, 0].numpy()
    x = (y > 0.5).astype(np.int8)
    return cuts.conductance(g, x), cuts.sweep(g, y)[0]


def evaluate(a):
    code = definitions(a.code)
    f, h = code["ModelSpectral"](), code["ModelPartitioning"]()
    w = torch.load(a.evaluate)
    f.load_state_dict(w["embedding"])
    h.load_state_dict(w["partitioning"])
    if a.networks:
        from sct.networks import NETWORKS, network
        jobs = [(dict(network=k), lambda k=k: network(k)) for k in NETWORKS]
    else:
        seed = lambda fam, i: [graphs.SPLITS[a.split], graphs.FAMILIES.index(fam), a.n, i]  # as in dataset()
        jobs = [(dict(family=fam, graph=i), lambda fam=fam, i=i: graphs.sample(fam, a.n, np.random.default_rng(seed(fam, i))))
                for i in range(a.first, a.first + a.graphs) for fam in graphs.FAMILIES]
    records = []
    for name, make in jobs:
        g = make()
        for s in range(1, a.search_seeds + 1):
            torch.manual_seed(s)
            predict(f, h, g)  # start-up is not timed
            t, first = search.Tracker(g, a.budget, select=(8, 64)), None
            while t.running():
                b = to_batch(g)
                with torch.no_grad():
                    y = h(embed(f, b))[:, 0].numpy()
                phi, x = cuts.sweep(g, y)
                first = first or dict(first=float(phi), first_seconds=t.time())
                t.add(phi, x)
            records.append(dict(name, n=g.n, m=len(g.indices) // 2, method="Gatti et al.", seed=s, best=float(t.best), seconds=t.time(), trace=t.trace, candidates=t.candidates, **first))
            print(name, s, first, t.best, t.candidates, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(meta=dict(args=vars(a), started=time.ctime()), records=records)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", required=True, help="the authors' training.py")
    p.add_argument("--nmin", type=int, default=100)
    p.add_argument("--nmax", type=int, default=1000)
    p.add_argument("--minutes", type=float, default=60, help="for each of the two modules")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--evaluate", help="weights to evaluate; nothing is trained")
    p.add_argument("--networks", action="store_true", help="evaluate on the real networks instead of synthetic graphs")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--first", type=int, default=20, help="index of the first graph")
    p.add_argument("--graphs", type=int, default=10, help="per family")
    p.add_argument("--budget", type=float, default=10, help="seconds for each search")
    p.add_argument("--search-seeds", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.evaluate:
        return evaluate(a)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng([graphs.SPLITS["train"], a.seed, 77])
    code = definitions(a.code)
    f, h = code["ModelSpectral"](), code["ModelPartitioning"]()
    val = [(fam, g) for fam in graphs.FAMILIES for n in (100, 1000) for g in graphs.dataset("val", fam, n, 3)]
    draw = lambda: graphs.sample(graphs.FAMILIES[rng.integers(len(graphs.FAMILIES))], int(np.exp(rng.uniform(np.log(a.nmin), np.log(a.nmax)))), rng)
    log = []
    for stage, net in (("embedding", f), ("partitioning", h)):
        opt, start, shown, seen, losses, best = torch.optim.Adam(net.parameters(), 1e-4), time.time(), 0, 0, [], np.inf
        while time.time() - start < 60 * a.minutes:
            opt.zero_grad()
            for _ in range(5):
                b = to_batch(draw())
                loss = code["loss_embedding"](f(b), code["laplacian"](b)) if stage == "embedding" else code["loss_normalized_cut"](h(embed(f, b)), b)
                (loss / 5).backward()
                losses.append(loss.item())
            opt.step()
            seen += 5
            if time.time() - start > shown * a.minutes * 6:
                shown += 1
                e = dict(stage=stage, graphs=seen, loss=float(np.mean(losses[-500:])), seconds=time.time() - start)
                if stage == "partitioning":
                    r = np.array([predict(f, h, g) for _, g in val])
                    e.update(phi=float(np.mean(np.minimum(r[:, 0], 1))), phi_sweep=float(np.mean(r[:, 1])))
                    if e["phi_sweep"] < best:  # keep the best checkpoint, as for SCT
                        best = e["phi_sweep"]
                        torch.save(dict(embedding=f.state_dict(), partitioning=h.state_dict()), a.out)
                log.append(e)
                print({k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}, flush=True)
                Path(a.out).with_suffix(".json").write_text(json.dumps(dict(args=vars(a), log=log), indent=1))


if __name__ == "__main__":
    main()
