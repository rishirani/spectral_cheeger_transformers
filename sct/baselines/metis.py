"""METIS bisections with random seeds, size targets and imbalances."""
import numpy as np
import pymetis

from .. import cuts

UFACTORS = (1, 30, 100, 300)  # allowed imbalance in units of 0.001


def metis(g, tracker, rng):
    index = pymetis.zero_copy_dtype() if hasattr(pymetis, "zero_copy_dtype") else np.int32
    ptr, idx, w = (np.asarray(a, dtype=index) for a in (g.indptr, g.indices, g.deg))
    r = 0
    while tracker.running():
        target = rng.uniform(0.08, 0.5)
        opt = pymetis.Options(seed=int(rng.integers(2**31 - 1)), ufactor=int(rng.choice(UFACTORS)))
        part = pymetis.part_graph(2, xadj=ptr, adjncy=idx, vweights=w, tpwgts=[target, 1 - target],
                                  recursive=True, options=opt)[1]
        x = np.asarray(part, np.int8)
        tracker.add(cuts.conductance(g, x), x)
        r += 1
    return r
