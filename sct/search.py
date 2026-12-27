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

    def _refine(self, x):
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
        z, after = self.model(torch.as_tensor(np.asarray(s, np.float32), device=self.device), context, self.pi)
        if self.model.carry and keep:
            self.age = (self.age + 1) % self.reset
            self.state = after[:keep].clone() if self.age else None
        nxt = 2 * soft_cut(z, self.pi, self.beta) - 1
        return z.cpu().numpy(), nxt.cpu().numpy()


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

    step is what improves the branches. "sct" is the network. The others are controls, with the same search and no
    network (model is ignored): "moves" makes the best single-node moves until none helps, "none" keeps the branch.
    """
    lam, V = modes(g, model.config["modes"] if step == "sct" else K)
    net = Bound(model, g, lam, V) if step == "sct" else None
    improve = {"sct": None, "moves": cuts.moves, "none": lambda g, x: (cuts.conductance(g, x), x)}[step]

    def start():
        phi, x = cuts.sweep(g, random_combination(V, rng))
        tracker.add(phi, x)
        return phi, x, 2.0 * x - 1

    phi, x = cuts.sweep(g, V[:, 0])
    tracker.add(phi, x)
    size, random_slots, r = max(1, batch // branch), int(fresh * batch), 0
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
        z, nxt = net(tokens) if net else (tokens, [None] * batch)
        tracker.refined.clear()
        new, r = [], r + 1
        for row, token in zip(z, nxt):
            if not tracker.running():
                break
            phi, x = improve(g, (row > 0).astype(np.int8)) if improve else cuts.sweep(g, row)
            tracker.add(phi, x)
            new.append((phi, x, token))
        if feed_refined:
            new += [(p, x, 2.0 * x - 1) for p, x in tracker.refined]
        beam = prune(beam + new, size, distance * g.n)
    return r


def refine_passes(g, model, s, passes, lam, V):
    """Best swept cut of a single chain, including the starting cut s in {0,1}^N."""
    net, best = Bound(model, g, lam, V), (cuts.conductance(g, s), s)
    token = (2.0 * s - 1)[None]
    for _ in range(passes):
        z, token = net(token, keep=1)
        best = min(best, cuts.sweep(g, z[0]), key=lambda c: c[0])
    return best
