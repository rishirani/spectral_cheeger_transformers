"""Train SCT on graphs generated on the fly. Example: python scripts/train.py --steps 3000 --seed 0"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sct import cuts, graphs, model as sct_model, search
from sct.baselines.metis import metis
from sct.loss import expected_ncut
from sct.spectral import modes, random_combination
from sct.variants import VARIANTS


def stuck_cut(g, V, rng, radius, rounds=2):
    """A cut that no single-node move improves, as the search meets them: greedy moves from a random start, then up to
    `rounds` perturbations followed by moves, each kept if it is better."""
    best = cuts.moves(g, cuts.sweep(g, random_combination(V, rng))[1])
    for _ in range(rng.integers(rounds + 1)):
        best = min(best, cuts.moves(g, cuts.perturb(g, best[1], radius * g.n, rng)), key=lambda c: c[0])
    return best[1]


class Batches(IterableDataset):
    """Padded batches. Each graph comes from a random family, with a random kind of starting cut.

    stuck: share of the starting cuts that greedy moves cannot improve. Half of these are then perturbed, as in the search.
    """

    def __init__(self, n, batch, k, seed, radius=0.2, stuck=0.0):
        self.n, self.batch, self.k, self.seed, self.radius, self.stuck = n, batch, k, seed, radius, stuck

    def __iter__(self):
        torch.set_num_threads(1)
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([graphs.SPLITS["train"], self.seed, self.n, info.id if info else 0])
        B, N = self.batch, self.n
        while True:
            A, V = np.zeros((B, N, N), np.float32), np.zeros((B, N, self.k), np.float32)
            d, s, lam, n = np.zeros((B, N), np.float32), np.zeros((B, N), np.float32), np.zeros((B, self.k), np.float32), np.zeros(B, np.float32)
            for b in range(B):
                g = graphs.sample(graphs.FAMILIES[rng.integers(len(graphs.FAMILIES))], N, rng)
                m = g.n
                lam[b], V[b, :m] = modes(g, self.k)
                if self.stuck and rng.random() < self.stuck:
                    x = stuck_cut(g, V[b, :m], rng, self.radius)
                    if rng.random() < 0.5:
                        x = cuts.perturb(g, x, self.radius * m, rng)
                    A[b, np.repeat(np.arange(m), g.deg), g.indices] = 1
                    d[b, :m], s[b, :m], n[b] = g.deg, 2.0 * x - 1, m
                    continue
                # spectral cut, sweep of a random combination, or a perturbation of one of these
                kind = rng.integers(3)
                spectral = kind == 0 or (kind == 2 and rng.random() < 0.5)
                x = cuts.sweep(g, V[b, :m, 0] if spectral else random_combination(V[b, :m], rng))[1]
                if kind == 2:
                    x = cuts.perturb(g, x, self.radius * m, rng)
                A[b, np.repeat(np.arange(m), g.deg), g.indices] = 1
                d[b, :m], s[b, :m], n[b] = g.deg, 2.0 * x - 1, m
            yield tuple(map(torch.from_numpy, (A, d, lam, V, s, n)))


def unrolled_loss(model, batch, beta, passes, random_signs=False):
    A, d, lam, V, s, n = batch
    if random_signs:
        V = V * (2.0 * torch.randint(2, (len(V), 1, V.shape[2]), device=V.device) - 1)
    pi, loss = d / d.sum(1, keepdim=True), 0.0
    context = model.context(lam, V, pi, n)
    for _ in range(passes):
        z, context = model(s, context, pi, n)
        y = sct_model.soft_cut(z, pi, beta)
        loss = loss + expected_ncut(y, A, d).mean() / passes
        s = 2 * y - 1
    return loss


class Validation:
    """Mean excess conductance over METIS + MQI on fixed graphs, by family, for 10 passes from the spectral cut."""

    def __init__(self, n, k, per_family, seconds=0.1):
        self.items = []
        for f in graphs.FAMILIES:
            for g in graphs.dataset("val", f, n, per_family):
                t = search.Tracker(g, seconds)
                metis(g, t, np.random.default_rng(0))
                lam, V = modes(g, k)
                p, x = cuts.sweep(g, V[:, 0])
                self.items.append([f, g, lam, V, x, p, min(t.best, p)])
        self.spectral = {f: 100 * np.mean([i[5] / i[6] - 1 for i in self.items if i[0] == f]) for f in graphs.FAMILIES}

    def __call__(self, model, passes=10):
        out = {f: [] for f in graphs.FAMILIES}
        for f, g, lam, V, x, _, ref in self.items:
            out[f].append(100 * (search.refine_passes(g, model, x, passes, lam, V)[0] / ref - 1))
        return {f: float(np.mean(v)) for f, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--passes", type=int, default=10)
    p.add_argument("--modes", type=int, default=24)
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--shared", action="store_true", help="modes do not attend to the cut, so they are computed once per graph")
    p.add_argument("--carry", action="store_true", help="feed the output mode tokens back, together with the cut")
    p.add_argument("--variant", choices=list(VARIANTS), help="a network for the ablations, see sct/variants.py")
    p.add_argument("--stuck", type=float, default=0.0, help="share of starting cuts that greedy moves cannot improve")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-graphs", type=int, default=20, help="per family")
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="default: weights/sct_n<n>_seed<seed>.pt")
    a = p.parse_args()
    out = Path(a.out or f"weights/sct_n{a.n}_seed{a.seed}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    def build():
        if not a.variant:
            return sct_model.SCT(a.modes, a.channels, shared=a.shared, carry=a.carry)
        m = VARIANTS[a.variant](modes=a.modes)
        m.variant = a.variant
        return m
    model = build().to(a.device)
    validate = Validation(a.n, a.modes, a.val_graphs)
    print("spectral cut:", {f: round(v, 2) for f, v in validate.spectral.items()}, flush=True)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    warm = max(1, min(100, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, i - warm) / max(1, a.steps - warm)))))
    data = iter(DataLoader(Batches(a.n, a.batch, a.modes, a.seed, stuck=a.stuck), batch_size=None, num_workers=a.workers))
    best, log, start = np.inf, [], time.time()
    for step in range(1, a.steps + 1):
        beta = 0.5 * 10 ** (step / a.steps)
        loss = unrolled_loss(model, [t.to(a.device) for t in next(data)], beta, a.passes, random_signs=a.variant is not None)
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % a.val_every == 0 or step == a.steps:
            cpu = build()
            cpu.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
            val = validate(cpu)
            mean = float(np.mean(list(val.values())))
            log.append(dict(step=step, loss=loss.item(), grad_norm=float(norm), excess=val, mean_excess=mean, seconds=time.time() - start))
            print(f"{step:6d}  loss {loss.item():.4f}  val excess {mean:.2f}%", {f: round(v, 2) for f, v in val.items()}, f"{time.time() - start:.0f}s", flush=True)
            if mean < best:
                best = mean
                sct_model.save(cpu, out, step=step, args=vars(a))
            out.with_suffix(".json").write_text(json.dumps(dict(args=vars(a), spectral=validate.spectral, log=log), indent=1))


if __name__ == "__main__":
    main()
