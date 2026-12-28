"""Variants of the network for the ablations. Each one has the interface of `sct.model.SCT`.

node_tied    weights tied to node positions: a token is a vector in R^N, with nodes sorted by the first mode. One size only.
node_wise    weights shared by all nodes and no attention: every node is processed alone, from its cut value and modes.
mixer        spectral mixer: a learned linear map between modes in place of attention, and no cut token.
softmax      attention with a softmax over the tokens.

The first three and softmax do not keep the sign symmetry, so they are trained with random signs of the modes.
"""
import torch
from torch import nn

from .model import SCT, Layer


def spectrum(lam):
    return torch.stack([torch.ones_like(lam), lam.sqrt(), (lam[:, :1] / lam).sqrt()], -1)  # (B, K, 3)


class NodeTied(nn.Module):
    """A transformer over the cut and the modes, with softmax attention and tokens in R^N."""

    def __init__(self, modes=24, channels=16, heads=4, layers=3, n=100):
        super().__init__()
        self.config = dict(modes=modes, channels=channels, heads=heads, layers=layers, n=n)
        self.n, self.shared, self.carry = n, False, False
        self.read = nn.Linear(n, channels, bias=False)
        self.spectrum = nn.Linear(3, channels)
        self.cut = nn.Parameter(torch.zeros(channels))
        layer = nn.TransformerEncoderLayer(channels, heads, 2 * channels, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.write = nn.Linear(channels, n, bias=False)

    def context(self, lam, V, pi, n=None):
        order = torch.argsort(V[:, :, 0].masked_fill(pi == 0, torch.inf), dim=1)  # padding goes last
        sorted_V = V.gather(1, order[..., None].expand_as(V))
        pad = lambda x: nn.functional.pad(x, (0, self.n - x.shape[-1]))
        return order, self.read(pad(sorted_V.transpose(1, 2))) + self.spectrum(spectrum(lam)), pad

    def forward(self, s, context, pi, n=None):
        order, tokens, pad = context
        order = order.expand(len(s), -1)
        cut = self.read(pad(s.gather(1, order))) + self.cut
        h = self.body(torch.cat([cut[:, None], tokens.expand(len(s), -1, -1)], 1))[:, 0]
        z = torch.empty_like(s).scatter(1, order, self.write(h)[:, : s.shape[1]])
        return s + z, context


class NodeWise(nn.Module):
    """A multilayer perceptron applied to each node, on its cut value and its modes."""

    def __init__(self, modes=24, channels=48, layers=3):
        super().__init__()
        self.config = dict(modes=modes, channels=channels, layers=layers)
        self.shared, self.carry = False, False
        sizes = [modes + 1] + [channels] * layers
        self.net = nn.Sequential(*[m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.Tanh())], nn.Linear(channels, 1))

    def context(self, lam, V, pi, n=None):
        return V

    def forward(self, s, context, pi, n=None):
        return s + self.net(torch.cat([s[..., None], context.expand(len(s), -1, -1)], -1))[..., 0], context


class Mixer(nn.Module):
    """H <- H + tanh(V B V^T D H W), from H = V E(lambda). It ignores the given cut, so further passes change nothing."""

    def __init__(self, modes=24, channels=24, layers=3):
        super().__init__()
        self.config = dict(modes=modes, channels=channels, layers=layers)
        self.shared, self.carry = False, False
        self.lift = nn.Parameter(0.3 * torch.randn(modes, channels))
        self.scale = nn.Linear(3, channels)
        self.B = nn.ParameterList(nn.Parameter(torch.eye(modes) + 0.1 * torch.randn(modes, modes)) for _ in range(layers))
        self.W = nn.ModuleList(nn.Linear(channels, channels, bias=False) for _ in range(layers))
        self.w_out = nn.Parameter(0.1 * torch.randn(channels))

    def context(self, lam, V, pi, n=None):
        H = V @ (self.lift * self.scale(spectrum(lam)))
        for B, W in zip(self.B, self.W):
            H = H + torch.tanh(V @ (B @ (V.transpose(1, 2) @ (pi[..., None] * W(H)))))
        return H @ self.w_out

    def forward(self, s, context, pi, n=None):
        return context.expand(len(s), -1), context


class SoftmaxLayer(Layer):
    """As Layer, with a softmax over the tokens that a token attends to. `cache` is inherited."""

    def forward(self, H, pi, n):
        """The mode tokens (B, K, N, C), which attend only to each other."""
        B, _, N, C = H.shape
        keys, values = self.cache(H, pi, n)
        R = H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * C) + 1e-6)
        q = nn.functional.linear(R, self.qk.weight.chunk(2)[0]).view(B, -1, N, self.h, C // self.h).permute(0, 3, 1, 2, 4).flatten(3)
        m = (q @ keys.transpose(2, 3) / (C // self.h) ** 0.5).softmax(-1) @ values
        return self.update(H, m.view(B, self.h, -1, N, C // self.h).permute(0, 2, 3, 1, 4).flatten(3), n)

    def cut_step(self, H, pi, n, K, V):
        """The cut tokens (B, 1, N, C), which attend to the modes and to themselves."""
        B, _, N, C = H.shape
        d = C // self.h
        R = H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * C) + 1e-6)
        split = lambda x: x.view(B, N, self.h, d).permute(0, 2, 1, 3).flatten(2)[:, :, None]  # (B, h, 1, N C/h)
        W_q, W_k = self.qk.weight.chunk(2)
        q, own = split(nn.functional.linear(R, W_q)), split(nn.functional.linear(R, W_k) * pi)
        own = (q * own).sum(3, keepdim=True)
        modes = (q.permute(2, 1, 0, 3) @ K.transpose(2, 3)).permute(2, 1, 0, 3) if len(K) == 1 else q @ K.transpose(2, 3)
        a = (torch.cat([own, modes], 3) / d**0.5).softmax(-1)
        b = a[..., 1:]
        m = (b.permute(2, 1, 0, 3) @ V).permute(2, 1, 0, 3) if len(V) == 1 else b @ V
        m = a[..., :1] * split(self.v(R)) + m
        return self.update(H, m.view(B, self.h, N, d).permute(0, 2, 1, 3).flatten(2)[:, None], n)

    def update(self, H, m, n):
        H = H + self.o(m)
        R = H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * H.shape[3]) + 1e-6)
        return H + self.f2(torch.tanh(self.f1(R)))


class Softmax(SCT):
    """The masked form with a softmax. The modes are cached as in SCT."""

    def __init__(self, modes=24, channels=16, heads=4, layers=3):
        super().__init__(modes, channels, heads, layers, shared=True)
        self.config = dict(modes=modes, channels=channels, heads=heads, layers=layers)
        self.layers = nn.ModuleList(SoftmaxLayer(channels, heads) for _ in range(layers))


VARIANTS = {"node_tied": NodeTied, "node_wise": NodeWise, "mixer": Mixer, "softmax": Softmax}
