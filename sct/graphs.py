"""The five graph families (Appendix A of the paper)."""
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FAMILIES = ("two_blocks", "many_blocks", "geometric", "preferential", "roach")
SPLITS = {"train": 0, "val": 1, "test": 2}


@dataclass
class Graph:
    indptr: np.ndarray
    indices: np.ndarray

    @property
    def n(self):
        return len(self.indptr) - 1

    @property
    def deg(self):
        return np.diff(self.indptr)

    def adjacency(self):
        return sp.csr_matrix((np.ones(len(self.indices)), self.indices, self.indptr), shape=(self.n, self.n))


def from_edges(n, e):
    """Simple graph on the largest component of the given edges."""
    e = np.asarray(e).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).astype(np.int8).tocsr()
    count, label = connected_components(a, directed=False)
    if count > 1:
        keep = np.flatnonzero(label == np.bincount(label).argmax())
        a = a[keep][:, keep]
    a.sort_indices()
    return Graph(a.indptr.astype(np.int32), a.indices.astype(np.int32))


def _pairs(m, p, rng):
    """Each of the pairs i<j of range(m) independently with probability p, in time linear in the output."""
    total = m * (m - 1) // 2
    k = rng.binomial(total, p)
    if k > total // 4:
        t = rng.permutation(total)[:k]
    else:
        t = np.empty(0, np.int64)
        while len(t) < k:
            t = np.unique(np.concatenate([t, rng.integers(total, size=k + 16)]))
        t = rng.permutation(t)[:k]
    j = ((1 + np.sqrt(1 + 8 * t.astype(float))) / 2).astype(np.int64)
    j -= j * (j - 1) // 2 > t
    j += (j + 1) * j // 2 <= t
    return np.stack([t - j * (j - 1) // 2, j], 1)


def _blocks(sizes, p_in, p_out, rng):
    start = np.concatenate([[0], np.cumsum(sizes)])
    block = np.repeat(np.arange(len(sizes)), sizes)
    between = _pairs(start[-1], p_out, rng)
    between = between[block[between[:, 0]] != block[between[:, 1]]]
    return np.concatenate([between] + [_pairs(s, p_in, rng) + o for s, o in zip(sizes, start)])


def _edges(family, n, rng):
    q = 100 / n
    if family == "two_blocks":
        first = round(rng.uniform(0.2, 0.5) * n)
        return _blocks([first, n - first], q * rng.uniform(0.12, 0.3), q * rng.uniform(0.01, 0.05), rng)
    if family == "many_blocks":
        k = rng.integers(max(2, n // 40), max(2, n // 25) + 1)
        sizes = 15 + rng.multinomial(n - 15 * k, np.full(k, 1 / k))
        return _blocks(sizes, rng.uniform(0.3, 0.45), rng.uniform(1, 2.5) / n, rng)
    if family == "geometric":
        return cKDTree(rng.random((n, 2))).query_pairs(np.sqrt(q) * rng.uniform(0.15, 0.2), output_type="ndarray")
    if family == "preferential":
        edges, ends = [(0, 2), (1, 2)], [0, 2, 1, 2]
        for u in range(3, n):
            new = set()
            while len(new) < 2:
                new.add(ends[rng.integers(len(ends))])
            for v in sorted(new):
                edges.append((u, v))
                ends += [u, v]
        return edges
    if family == "roach":
        h = n // 2
        b = round(rng.uniform(0.24, 0.76) * h)
        path = np.stack([np.arange(h - 1), np.arange(1, h)], 1)
        rungs = np.arange(h - b, h)
        rungs = rungs[(rng.random(b) < 0.9) | (rungs == h - 1)]
        i = rng.integers(h - b, h - 1, size=rng.integers(n // 20 + 1))
        side = rng.integers(2, size=len(i))
        diagonal = np.stack([i + side, h + i + 1 - side], 1)
        return np.concatenate([path, path + h, np.stack([rungs, rungs + h], 1), diagonal])
    raise ValueError(family)


def sample(family, n, rng):
    while True:
        g = from_edges(n, _edges(family, n, rng))
        if g.n >= 0.9 * n:
            return g


def dataset(split, family, n, count):
    """Fixed graphs; the seed depends on the split, family, size and position."""
    f = FAMILIES.index(family)
    return [sample(family, n, np.random.default_rng([SPLITS[split], f, n, i])) for i in range(count)]
