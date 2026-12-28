"""Anytime searches. Each one reports cuts to a Tracker until its time budget is spent."""
import heapq
import time

import numpy as np
import torch

from . import cuts
from .model import soft_cut
from .spectral import modes, random_combination


class Tracker:
    """Records the best conductance against wall-clock time and decides which candidates are refined.

    select=None: every distinct candidate is refined.
    select=(q, b): a candidate that beats all earlier ones is refined at once. In addition, after every b candidates,
    the q best ones not yet refined are refined. The rule is the same for every method.
    """

    def __init__(self, g, budget, refine=True, select=None):
        self.select, self.waiting, self.best_raw, self.refined = select, [], np.inf, []
        self.g, self.budget, self.do_refine = g, budget, refine
        self.best, self.cut, self.trace, self.seen = np.inf, None, [], set()
        self.counts = []  # like trace, with the number of cuts proposed in place of the time
        self.candidates = 0
        self.later = None  # a list: refinements wait there until flush() is called
        self.start = time.perf_counter()

    def time(self):
        return time.perf_counter() - self.start

    def running(self):
        return self.time() < self.budget

    def add(self, phi, x):
        self.candidates += 1
        if self.select and self.candidates % self.select[1] == 0:
            for _ in range(min(self.select[0], len(self.waiting))):
                if self.running():
                    self._refine(heapq.heappop(self.waiting)[2])
        k = cuts.key(x)
        if k in self.seen or not np.isfinite(phi):
            return
        self.seen.add(k)
        self._record(phi, x)
        if self.do_refine:
            if self.select is None or phi < self.best_raw:
                self._refine(x)
            else:
                heapq.heappush(self.waiting, (phi, len(self.seen), x))
        self.best_raw = min(self.best_raw, phi)

    def flush(self):
        """Do the refinements that wait."""
        jobs, self.later = self.later, []
        for x in jobs:
            if self.running():
                self._refine(x, now=True)

    def _refine(self, x, now=False):
        if self.later is not None and not now:
            self.later.append(x)
            return
        phi, y = cuts.refine(self.g, x)
        self._record(phi, y)
        self.refined.append((phi, y))

    def _record(self, phi, x):
        t = self.time()
        if phi < self.best and t <= self.budget:
            self.best, self.cut = phi, x
            self.trace.append((t, phi))
            self.counts.append((self.candidates, phi))


class Bound:
    """A model tied to the modes of one graph.

    With carry=True, the first `keep` rows of each call are chains that continue from their own mode tokens. They
    return to the true modes every `reset` passes, the length of the chains seen in training. Other rows are new cuts
    and start from the true modes.
    """

    reset = 10
    piece = 2_000_000  # cuts times nodes that go to the GPU at once in start(); more can exhaust its memory

    def __init__(self, model, g, lam, V, beta=5.0):
        self.model, self.beta = model, beta
        self.device = next(model.parameters()).device
        as_t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.device)[None]
        self.pi = as_t(g.deg / g.deg.sum())
        with torch.inference_mode():
            self.context = model.context(as_t(lam), as_t(V), self.pi)
        self.state, self.age = None, 0

    @torch.inference_mode()
    def __call__(self, s, keep=0):
        """One pass on a batch of cut tokens (B, N). Returns z and the next tokens 2y - 1."""
        context = self.context
        if self.model.carry and self.state is not None:
            context = torch.cat([self.state, context.expand(len(s) - len(self.state), -1, -1, -1)])
        z, nxt = self.forward(s, keep)
        return z.cpu().numpy(), nxt.cpu().numpy()

    def forward(self, s, keep):
        context = self.context
        if self.model.carry and self.state is not None:
            context = torch.cat([self.state, context.expand(len(s) - len(self.state), -1, -1, -1)])
        z, after = self.model(torch.as_tensor(np.asarray(s, np.float32), device=self.device), context, self.pi)
        if self.model.carry and keep:
            self.age = (self.age + 1) % self.reset
            self.state = after[:keep].clone() if self.age else None
        return z, 2 * soft_cut(z, self.pi, self.beta) - 1

    @torch.inference_mode()
    def start(self, s, g):
        """One pass and the sweeps of all outputs on the device. Returns a function that waits for the result:
        lists of conductances and cuts, and the next tokens. On a GPU the CPU is free until that function is called."""
        if not hasattr(self, "edges"):
            u, v = np.repeat(np.arange(g.n), g.deg), g.indices
            self.edges = [torch.as_tensor(a[u < v].astype(np.int64), device=self.device) for a in (u, v)]
            self.deg = torch.as_tensor(g.deg.astype(np.float32), device=self.device)
        parts, size = [], max(1, self.piece // g.n)
        for i in range(0, len(s), size):
            z, nxt = self.forward(s[i : i + size], 0)
            parts.append((*sweep_batch(z, *self.edges, self.deg), nxt))

        def wait():
            c, v, x, nxt = (np.concatenate([a.cpu().numpy() for a in column]) for column in zip(*parts))
            c, v = c.astype(np.int64), v.astype(np.int64)
            return c / np.minimum(v, int(g.deg.sum()) - v), x, nxt
        return wait


def sweep_batch(z, u, v, deg):
    """Best threshold cut of every row of z (B, N), as cuts.sweep. (u, v) lists every edge once.

    Returns the cut size, the volume and the 0/1 array. Counts are whole numbers in float32, exact below 2^24.
    """
    order = torch.argsort(z, dim=1, stable=True)
    rank = torch.empty_like(order).scatter_(1, order, torch.arange(z.shape[1], device=z.device).expand_as(order))
    a, b = rank[:, u], rank[:, v]
    one = torch.ones_like(a, dtype=torch.float32)
    # an edge is cut by the k-th threshold if exactly one end has rank <= k
    cut = torch.zeros_like(z).scatter_add_(1, torch.minimum(a, b), one).scatter_add_(1, torch.maximum(a, b), -one).cumsum(1)[:, :-1]
    vol = deg[order].cumsum(1)[:, :-1]
    best = (cut / torch.minimum(vol, deg.sum() - vol)).argmin(1, keepdim=True)
    return cut.gather(1, best)[:, 0], vol.gather(1, best)[:, 0], (rank <= best).to(torch.int8)


def beam_search(g, model, tracker, rng, B=8, M=8, radius=0.2, rounds=None, connected=True):
    """Algorithm 1. The pool holds the swept cuts; refinement in the tracker does not feed back into it."""
    lam, V = modes(g, model.config["modes"])
    pool = {}

    def add(phi, x):
        pool.setdefault(cuts.key(x), (phi, x))
        tracker.add(phi, x)

    chains = []
    for z in [V[:, 0]] + [random_combination(V, rng) for _ in range(B)]:
        phi, x = cuts.sweep(g, z)
        add(phi, x)
        chains.append(2.0 * x - 1)
    net, chains, r = Bound(model, g, lam, V), np.stack(chains), 0
    while tracker.running() and (rounds is None or r < rounds):
        top = sorted(pool.values(), key=lambda c: c[0])[:M]
        flips = [2.0 * cuts.perturb(g, x, radius * g.n, rng, connected) - 1 for _, x in top]
        z, nxt = net(np.concatenate([chains, np.stack(flips)]) if flips else chains, keep=B + 1)
        chains, r = nxt[: B + 1], r + 1
        for row in z:
            if not tracker.running():
                break
            add(*cuts.sweep(g, row))
    return r


def prune(candidates, size, distance):
    """The best `size` distinct cuts, skipping any that differs in fewer than `distance` nodes from a better one kept.

    candidates: list of (conductance, cut, token). A set and its complement are the same cut.
    """
    candidates = sorted(candidates, key=lambda c: c[0])
    X = np.stack([c[1] for c in candidates]).astype(np.float32) * 2 - 1
    near = (X.shape[1] - np.abs(X @ X.T)) / 2 < max(distance, 0.5)
    keep = []
    for i in range(len(candidates)):
        if len(keep) == size:
            break
        if not near[i, keep].any():
            keep.append(i)
    return [candidates[i] for i in keep]


def pruned_beam_search(g, model, tracker, rng, batch=64, branch=4, radius=0.2, distance=0.0, fresh=0.0, feed_refined=False,
                       rounds=None, step="sct", K=24, connected=True):
    """Beam search with pruning. The network sees `batch` cuts per round and the beam keeps the batch / branch best.

    A cut that enters the beam is first continued from its own soft output. All its other branches are perturbations
    of the cut. distance: smallest number of differing nodes within the beam, as a fraction of n. fresh: fraction of
    the batch given to random starts. feed_refined: refined cuts also compete for the beam.

    step is what improves the branches. "sct" is the network. "sct+moves" makes single-node moves on the swept output of
    the network, and continues from the resulting cut instead of the soft output. The others are controls, with the
    same search and no network (model is ignored): "moves" makes the best single-node moves until none helps, "none" keeps the branch.

    On a GPU, the sweeps run on the GPU too, and the CPU refines the cuts of one round during the pass of the next.
    """
    lam, V = modes(g, model.config["modes"] if step.startswith("sct") else K)
    net = Bound(model, g, lam, V) if step.startswith("sct") else None

    def combine(g, z):
        phi, x = cuts.sweep(g, z)
        return cuts.moves(g, x)

    improve = {"sct": cuts.sweep, "sct+moves": combine, "moves": cuts.moves, "none": lambda g, x: (cuts.conductance(g, x), x)}[step]

    def start():
        phi, x = cuts.sweep(g, random_combination(V, rng))
        tracker.add(phi, x)
        return phi, x, 2.0 * x - 1

    phi, x = cuts.sweep(g, V[:, 0])
    tracker.add(phi, x)
    size, random_slots, r = max(1, batch // branch), int(fresh * batch), 0
    if net and net.device.type != "cpu":
        tracker.later = []
    beam = prune([(phi, x, 2.0 * x - 1)] + [start() for _ in range(size - 1)], size, distance * g.n)
    while tracker.running() and (rounds is None or r < rounds):
        tokens = [t for _, _, t in beam if t is not None]
        beam = [(p, x, None) for p, x, _ in beam]  # a soft output is continued once
        tokens += [start()[2] for _ in range(random_slots)]
        i = 0
        while len(tokens) < batch:
            tokens.append(2.0 * cuts.perturb(g, beam[i % len(beam)][1], radius * g.n, rng, connected) - 1)
            i += 1
        tokens = np.stack(tokens[:batch])
        if net and net.device.type != "cpu":
            wait = net.start(tokens, g)
            tracker.refined.clear()
            tracker.flush()
            swept = wait()
        else:
            swept = None
            tracker.refined.clear()
        z, nxt = (swept[1], swept[2]) if swept else net(tokens) if net else ((tokens > 0).astype(np.int8), [None] * batch)
        new, r = [], r + 1
        for i, (row, token) in enumerate(zip(z, nxt)):
            if not tracker.running():
                break
            if swept:
                phi, x = cuts.moves(g, row) if step == "sct+moves" else (float(swept[0][i]), row)
            else:
                phi, x = improve(g, row)
            tracker.add(phi, x)
            new.append((phi, x, 2.0 * x - 1 if step == "sct+moves" else token))
        if feed_refined:
            new += [(p, x, 2.0 * x - 1) for p, x in tracker.refined]
        beam = prune(beam + new, size, distance * g.n)
    if tracker.later:
        tracker.flush()
    return r


def refine_passes(g, model, s, passes, lam, V):
    """Best swept cut of a single chain, including the starting cut s in {0,1}^N."""
    net, best = Bound(model, g, lam, V), (cuts.conductance(g, s), s)
    token = (2.0 * s - 1)[None]
    for _ in range(passes):
        z, token = net(token, keep=1)
        best = min(best, cuts.sweep(g, z[0]), key=lambda c: c[0])
    return best
