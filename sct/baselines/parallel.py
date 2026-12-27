"""Run an anytime method on several CPU cores at once, with different seeds, and merge the results."""
import multiprocessing as mp

import numpy as np

from .. import search


def _worker(f, g, budget, select, seed, barrier, queue):
    barrier.wait()
    t = search.Tracker(g, budget, select=select)
    f(g, t, np.random.default_rng(seed))
    queue.put((t.trace, t.candidates, t.cut))


def on_all_cores(f, g, budget, cores, seed, select=(8, 64)):
    """f(g, tracker, rng) on `cores` processes that start together. The start of the processes is not timed.

    Returns the merged trace, the number of cuts proposed, and the best cut.
    """
    ctx = mp.get_context("fork")
    barrier, queue = ctx.Barrier(cores), ctx.Queue()
    ps = [ctx.Process(target=_worker, args=(f, g, budget, select, [*seed, c], barrier, queue)) for c in range(cores)]
    for p in ps:
        p.start()
    parts = [queue.get() for _ in ps]
    for p in ps:
        p.join()
    trace, best = [], np.inf
    for t, phi in sorted(e for part in parts for e in part[0]):
        if phi < best:
            best = phi
            trace.append((t, phi))
    cut = min(parts, key=lambda p: p[0][-1][1] if p[0] else np.inf)[2]
    return trace, sum(p[1] for p in parts), cut
