"""Spectral multistart: sweep the low modes, then random combinations of them."""
from .. import cuts
from ..spectral import modes, random_combination


def multistart(g, tracker, rng):
    _, V = modes(g, 11)
    r = 0
    while tracker.running():
        tracker.add(*cuts.sweep(g, V[:, r] if r < 8 else random_combination(V, rng)))
        r += 1
    return r
