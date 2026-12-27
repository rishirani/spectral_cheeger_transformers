"""Low modes of L v = lambda D v, scaled so that sum_u pi_u v(u)^2 = 1 with pi = d / vol."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def modes(g, k):
    """Returns (lam, V): eigenvalues 2..k+1 and the n x k matrix of eigenvectors."""
    d = g.deg.astype(float)
    r = 1 / np.sqrt(d)
    a = g.adjacency()
    a.data = np.repeat(r, g.deg) * r[g.indices]
    if g.n <= 300:
        w, u = eigh(np.eye(g.n) - a.toarray(), subset_by_index=[0, k])
    else:
        # Lanczos on the normalized adjacency matrix is fastest unless the spectral gap is small (paths, geometric
        # graphs at large n). Then it is cut short, and shift-invert, which does not depend on the gap, takes over.
        # Factorizing a large graph is slow unless it is very sparse, so Lanczos gets more time there.
        patient = g.n > 3000 and len(g.indices) > 3 * g.n
        v0 = np.random.default_rng(0).standard_normal(g.n)
        try:
            w, u = eigsh(a, k + 1, which="LA", v0=v0, tol=1e-8, maxiter=200 if patient else 20,
                         ncv=min(g.n, max(2 * k + 3, 60 if patient else 50)))
            w = 1 - w
        except ArpackNoConvergence:
            w, u = eigsh(sp.identity(g.n, format="csc") - a.tocsc(), k + 1, sigma=-1e-3, which="LM", v0=v0, tol=1e-8)
        o = np.argsort(w)
        w, u = w[o], u[:, o]
    return np.maximum(w[1:], 1e-12), u[:, 1:] * r[:, None] * np.sqrt(d.sum())


def random_combination(v, rng):
    """Gaussian combination of the m lowest modes, m uniform in 2..11."""
    m = min(int(rng.integers(2, 12)), v.shape[1])
    return v[:, :m] @ rng.standard_normal(m)
