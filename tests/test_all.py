import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from sct import cuts, graphs, search
from sct.loss import expected_ncut
from sct.model import SCT
from sct.spectral import modes


def small(rng, nmin=5, nmax=12):
    while True:
        n = int(rng.integers(nmin, nmax + 1))
        g = graphs.from_edges(n, graphs._pairs(n, rng.uniform(0.25, 0.6), rng))
        if g.n >= nmin:
            return g


def phi(A, x):
    x = np.asarray(x, bool)
    return A[x][:, ~x].sum() / min(A[x].sum(), A[~x].sum())


def all_cuts(n):
    for bits in itertools.product([0, 1], repeat=n):
        if 0 < sum(bits) < n:
            yield np.array(bits, np.int8)


def dense(g):
    A = g.adjacency().toarray()
    return A, torch.tensor(A)[None], torch.tensor(A.sum(1))[None]


def test_cut_routines_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        g = small(rng)
        A = g.adjacency().toarray()
        z = rng.standard_normal(g.n)
        thresholds = [phi(A, z <= t) for t in np.sort(z)[:-1]]
        p, x = cuts.sweep(g, z)
        assert p == pytest.approx(min(thresholds)) and p == pytest.approx(phi(A, x))

        x = np.zeros(g.n, np.int8)
        x[rng.permutation(g.n)[: rng.integers(1, g.n)]] = 1
        p, y = cuts.moves(g, x)
        assert p == pytest.approx(phi(A, y)) and p <= phi(A, x) + 1e-12
        for u in range(g.n):  # no single flip helps
            w = y.copy(); w[u] ^= 1
            assert w.sum() in (0, g.n) or phi(A, w) >= p - 1e-12

        d = A.sum(1)
        side = x if d @ x <= d.sum() / 2 else 1 - x
        subsets = [phi(A, c) for c in all_cuts(g.n) if (c <= side).all()]
        p, y = cuts.mqi(g, x)
        assert p == pytest.approx(min(subsets)) and p == pytest.approx(phi(A, y))
        assert cuts.refine(g, x)[0] >= min(phi(A, c) for c in all_cuts(g.n)) - 1e-12


def test_loss_equals_ncut_on_cuts_and_is_tight():
    rng = np.random.default_rng(1)
    for _ in range(15):
        g = small(rng, 5, 10)
        A, At, d = dense(g)
        vol = d.sum().item()
        X = np.stack(list(all_cuts(g.n))).astype(float)
        vs = X @ A.sum(1)
        psi = vol * ((X @ A) * (1 - X)).sum(1) / (vs * (vol - vs))
        en = lambda Y: expected_ncut(torch.tensor(Y), At.expand(len(Y), -1, -1), d.expand(len(Y), -1)).numpy()
        assert np.allclose(en(X), psi)
        bound = (1 - A.sum(1).max() / vol) * psi.min()
        y = torch.tensor(np.concatenate([rng.normal(size=(200, g.n)), 3 * (2 * X - 1)]), requires_grad=True)
        opt = torch.optim.Adam([y], 0.1)
        for _ in range(150):  # try to push the loss below the bound
            loss = expected_ncut(torch.sigmoid(y), At.expand(len(y), -1, -1), d.expand(len(y), -1))
            assert loss.min().item() >= bound - 1e-9
            opt.zero_grad(); loss.sum().backward(); opt.step()


def run(model, g, s, lam, V):
    t = lambda a: torch.tensor(np.asarray(a, float))[None]
    pi = t(g.deg / g.deg.sum())
    return model(t(s), model.context(t(lam), t(V), pi), pi)[0][0].detach().numpy()


@pytest.mark.parametrize("form", [{}, {"shared": True}, {"carry": True}])
def test_model_symmetries_size_and_padding(form):
    torch.manual_seed(0)
    rng = np.random.default_rng(2)
    model = SCT(**form).double()
    assert sum(p.numel() for p in model.parameters()) == 6224
    g = graphs.sample("two_blocks", 100, rng)
    lam, V = modes(g, 24)
    s = np.sign(rng.standard_normal(g.n))
    z = run(model, g, s, lam, V)
    assert np.allclose(run(model, g, s, lam, V * rng.choice([-1, 1], 24)), z, atol=1e-10)
    assert np.allclose(run(model, g, -s, lam, V), -z, atol=1e-10)
    p = rng.permutation(g.n)
    A = g.adjacency()[p][:, p]
    h = graphs.from_edges(g.n, np.stack(A.nonzero(), 1))
    assert np.allclose(run(model, h, s[p], lam, V[p]), z[p], atol=1e-10)

    H = torch.randn(2, 25, g.n, 16).double()
    pi = torch.tensor(g.deg / g.deg.sum())[None, None, :, None]
    n = torch.full((2, 1, 1, 1), float(g.n))
    layer = model.layers[0]
    assert torch.allclose(layer(H, pi, n, last=True), layer(H, pi, n)[:, :1], atol=1e-12)

    pad = lambda a: torch.tensor(np.concatenate([a, np.zeros((7,) + a.shape[1:])]))[None]
    pi, n = pad(g.deg / g.deg.sum()), torch.tensor([float(g.n)])
    zp, _ = model(pad(s), model.context(torch.tensor(lam)[None], pad(V), pi, n), pi, n)
    assert np.allclose(zp[0, : g.n].detach().numpy(), z, atol=1e-10)

    big = graphs.sample("geometric", 5000, rng)
    assert run(model, big, np.ones(big.n), *modes(big, 24)).shape == (big.n,)


@pytest.mark.parametrize("family", graphs.FAMILIES)
@pytest.mark.parametrize("n", [100, 1000])
def test_families_and_modes(family, n):
    g = graphs.dataset("val", family, n, 1)[0]
    A = g.adjacency()
    assert 0.9 * n <= g.n <= n and (A != A.T).nnz == 0 and A.diagonal().sum() == 0 and A.max() == 1
    lam, V = modes(g, 24)
    d = g.deg.astype(float)
    assert np.allclose(d[:, None] * V - A @ V, d[:, None] * V * lam, atol=1e-6)
    assert np.allclose(V.T @ (d[:, None] * V) / d.sum(), np.eye(24), atol=1e-6)


def test_shared_modes_equal_masked_attention():
    """The cached computation is the full layer with the scores from modes to the cut set to zero."""
    torch.manual_seed(0)
    rng = np.random.default_rng(4)
    model = SCT(shared=True).double()
    g = graphs.sample("geometric", 100, rng)
    lam, V = (torch.tensor(a)[None] for a in modes(g, 24))
    pi = torch.tensor(g.deg / g.deg.sum())[None]
    s = torch.tensor(np.sign(rng.standard_normal((5, g.n))))
    out, _ = model(s, model.context(lam, V, pi), pi)
    e = torch.stack([torch.ones_like(lam), lam.sqrt(), (lam[:, :1] / lam).sqrt()], -1) @ model.E
    rms = lambda H: H / torch.sqrt((H * H).mean((1, 2), keepdim=True) + 1e-6)
    mask = torch.ones(25, 25).double()
    mask[1:, 0] = 0
    for b in range(5):
        H = torch.cat([s[b][None, :, None] * model.c, V[0].T[..., None] * e[0][:, None]])
        for layer in model.layers:
            R = rms(H)
            q, k = (x.view(25, g.n, 4, 4) for x in layer.qk(R).chunk(2, -1))
            v = layer.v(R).view(25, g.n, 4, 4)
            a = torch.einsum("u,iuhc,juhc->hij", pi[0], q, k) / 2 * mask
            H = H + layer.o(torch.einsum("hij,juhc->iuhc", a, v).flatten(2))
            H = H + layer.f2(torch.tanh(layer.f1(rms(H))))
        assert torch.allclose(out[b], s[b] + H[0] @ model.w_out, atol=1e-10)


def test_carried_modes():
    """Chains keep their own modes; new cuts in the same batch start from the true modes; symmetries hold."""
    torch.manual_seed(0)
    rng = np.random.default_rng(5)
    model = SCT(carry=True)
    model.w_out.data *= 50  # at its small initial value the output hardly depends on the modes
    g = graphs.sample("geometric", 100, rng)
    lam, V = modes(g, 24)
    s = np.sign(rng.standard_normal((4, g.n)))
    net = search.Bound(model, g, lam, V)
    z1, nxt = net(s, keep=2)
    z2, _ = net(np.concatenate([nxt[:2], s[2:]]), keep=2)
    fresh = search.Bound(model, g, lam, V)(np.concatenate([nxt[:2], s[2:]]))[0]
    assert np.allclose(z2[2:], z1[2:], atol=1e-3) and np.allclose(z2[2:], fresh[2:], atol=1e-3)
    assert np.abs(z2[:2] - fresh[:2]).max() > 1e-2
    flipped = search.Bound(model, g, lam, V * rng.choice([-1, 1], 24))
    _, nxt = flipped(s, keep=2)
    assert np.allclose(flipped(np.concatenate([nxt[:2], s[2:]]))[0], z2, atol=1e-3)


def test_prune_keeps_the_best_cuts_at_a_distance():
    rng = np.random.default_rng(6)
    X = rng.integers(0, 2, (40, 30)).astype(np.int8)
    X[20:30] = 1 - X[:10]  # complements are the same cut
    phi = rng.random(40)
    phi[20:30] = phi[:10]
    dist = lambda a, b: min((a != b).sum(), (a == b).sum())
    for d in (0, 6):
        kept = search.prune([(p, x, None) for p, x in zip(phi, X)], 12, d)
        assert [c[0] for c in kept] == sorted(c[0] for c in kept) and len(kept) <= 12
        assert min(dist(a[1], b[1]) for i, a in enumerate(kept) for b in kept[:i]) >= max(d, 1)
        for p, x in zip(phi, X):  # whatever was left out is worse than all kept cuts or too close to a better one
            assert any((c[1] == x).all() for c in kept) or (len(kept) == 12 and p >= kept[-1][0]) or any(
                c[0] <= p and dist(c[1], x) < max(d, 1) for c in kept)


@pytest.mark.parametrize("options", [{}, dict(distance=0.05, fresh=0.125), dict(distance=0.05, fresh=0.125, feed_refined=True)])
def test_searches_report_true_conductance(options):
    torch.manual_seed(0)
    g = graphs.sample("geometric", 100, np.random.default_rng(7))
    model, A = SCT(shared=True), g.adjacency().toarray()
    for run in (search.beam_search, lambda *a, **k: search.pruned_beam_search(*a, batch=16, **options, **k)):
        for select in (None, (8, 64)):
            t = search.Tracker(g, 60, select=select)
            assert run(g, model, t, np.random.default_rng(0), rounds=8) == 8
            assert t.best == pytest.approx(phi(A, t.cut)) and t.best <= cuts.sweep(g, modes(g, 1)[1][:, 0])[0]
            assert len(t.refined) + len(t.waiting) <= len(t.seen)


@pytest.mark.parametrize("step", ["moves", "none"])
def test_controls_do_not_use_a_model(step):
    g = graphs.sample("many_blocks", 100, np.random.default_rng(5))
    t = search.Tracker(g, 60, select=(8, 64))
    assert search.pruned_beam_search(g, None, t, np.random.default_rng(0), batch=16, distance=0.05, fresh=0.125, step=step, rounds=5) == 5
    assert t.best == pytest.approx(cuts.conductance(g, t.cut)) and t.best <= cuts.sweep(g, modes(g, 1)[1][:, 0])[0]


def test_network_with_moves_returns_local_optima():
    g = graphs.sample("many_blocks", 100, np.random.default_rng(6))
    t = search.Tracker(g, 60, refine=False)
    search.pruned_beam_search(g, SCT(), t, np.random.default_rng(0), batch=16, distance=0.05, step="sct+moves", rounds=5)
    assert t.best == pytest.approx(cuts.conductance(g, t.cut)) and cuts.moves(g, t.cut)[0] == pytest.approx(t.best)


def test_perturb_stays_in_ball():
    rng = np.random.default_rng(3)
    g = graphs.sample("geometric", 100, rng)
    x = cuts.sweep(g, modes(g, 2)[1][:, 0])[1]
    for connected in (True, False):
        for _ in range(50):
            assert 1 <= (cuts.perturb(g, x, 20, rng, connected) != x).sum() <= 20


@pytest.mark.parametrize("family", graphs.FAMILIES)
@pytest.mark.parametrize("device", ["cpu"] + ["mps"] * torch.backends.mps.is_available() + ["cuda"] * torch.cuda.is_available())
def test_batched_sweep_equals_sweep(family, device):
    rng = np.random.default_rng(7)
    g = graphs.sample(family, 1000, rng)
    z = np.concatenate([modes(g, 8)[1].T, rng.standard_normal((8, g.n))]).astype(np.float32)
    u, v = np.repeat(np.arange(g.n), g.deg), g.indices.astype(np.int64)
    cut, vol, x = search.sweep_batch(*(torch.as_tensor(a, device=device) for a in (z, u[u < v], v[u < v], g.deg.astype(np.float32))))
    cut, vol, x = cut.cpu().numpy().astype(int), vol.cpu().numpy().astype(int), x.cpu().numpy()
    for i in range(len(z)):
        phi = cut[i] / min(vol[i], g.deg.sum() - vol[i])
        assert phi == pytest.approx(cuts.conductance(g, x[i]), rel=1e-12) and phi == pytest.approx(cuts.sweep(g, z[i])[0], rel=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available() and not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("step", ["sct", "sct+moves"])
def test_search_on_gpu(step):
    g = graphs.sample("geometric", 300, np.random.default_rng(8))
    model = SCT(shared=True).to("mps" if torch.backends.mps.is_available() else "cuda")
    t = search.Tracker(g, 60, select=(8, 64))
    assert search.pruned_beam_search(g, model, t, np.random.default_rng(0), batch=16, distance=0.05, step=step, rounds=6) == 6
    assert t.best == pytest.approx(cuts.conductance(g, t.cut))


def test_stuck_starts_are_local_optima():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from train import Batches, stuck_cut
    rng = np.random.default_rng(9)
    for family in graphs.FAMILIES:
        g = graphs.sample(family, 200, rng)
        x = stuck_cut(g, modes(g, 24)[1], rng, 0.2)
        assert cuts.moves(g, x)[0] == pytest.approx(cuts.conductance(g, x), rel=1e-12)
    s = next(iter(Batches(100, 4, 24, 0, stuck=1.0)))[4]
    assert set(np.unique(s.numpy())) <= {-1.0, 0.0, 1.0}


@pytest.mark.parametrize("name", ["node_tied", "node_wise", "mixer", "softmax"])
def test_variants(name, tmp_path):
    """Padding does not change the output, weights survive saving, and a pass runs on a single graph."""
    from sct.model import load, save
    from sct.variants import VARIANTS
    rng = np.random.default_rng(10)
    g = graphs.sample("two_blocks", 90, rng)
    lam, V = modes(g, 24)
    t = lambda a, pad=0: torch.nn.functional.pad(torch.tensor(np.asarray(a, np.float32)), (0, 0, 0, pad) if np.ndim(a) == 2 else (0, pad))[None]
    model = VARIANTS[name]()
    model.variant = name
    pi, s, n = g.deg / g.deg.sum(), 2.0 * (V[:, 0] > 0) - 1, torch.tensor([float(g.n)])
    out = [model(t(s, p), model.context(t(lam), t(V, p), t(pi, p), n), t(pi, p), n)[0][0, : g.n] for p in (0, 100 - g.n)]
    assert torch.allclose(out[0], out[1], atol=1e-4)
    save(model, tmp_path / "m.pt")
    again = load(tmp_path / "m.pt")
    assert torch.allclose(again(t(s), again.context(t(lam), t(V), t(pi), n), t(pi), n)[0][0], out[0], atol=1e-4)
    assert search.refine_passes(g, again, cuts.sweep(g, V[:, 0])[1], 2, lam, V)[0] <= cuts.sweep(g, V[:, 0])[0]
