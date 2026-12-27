"""The Spectral Cheeger Transformer. Tokens are functions on the nodes: the current cut, then K Laplacian modes."""
import torch
from torch import nn


class Layer(nn.Module):
    def __init__(self, c, heads, eps=0.1):
        super().__init__()
        self.h = heads
        self.qk = nn.Linear(c, 2 * c, bias=False)
        self.v = nn.Linear(c, c, bias=False)
        self.o = nn.Linear(c, c, bias=False)
        self.f1 = nn.Linear(c, 2 * c, bias=False)
        self.f2 = nn.Linear(2 * c, c, bias=False)
        with torch.no_grad():
            self.o.weight.mul_(eps)
            self.f2.weight.mul_(eps)

    def forward(self, H, pi, n, last=False):
        """last: update only the cut token, the one the output reads. Its value is the same either way."""
        B, _, N, C = H.shape
        h = self.h

        def rms(H):
            return H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * C) + 1e-6)

        def split(x):
            return x.view(B, -1, N, h, C // h).permute(0, 3, 1, 2, 4).flatten(3)

        R = rms(H)
        W_q, W_k = self.qk.weight.chunk(2)
        q, k = nn.functional.linear(R[:, :1] if last else R, W_q), nn.functional.linear(R, W_k)
        a = split(q * pi) @ split(k).transpose(2, 3) / (C // h) ** 0.5  # no softmax: keeps sign symmetry
        m = (a @ split(self.v(R))).view(B, h, -1, N, C // h).permute(0, 2, 3, 1, 4).flatten(3)
        H = (H[:, :1] if last else H) + self.o(m)
        return H + self.f2(torch.tanh(self.f1(rms(H))))


    def cut_step(self, H, pi, n, K, V):
        """Update only the cut tokens H (B, 1, N, C), given the scaled keys and the values of the modes from `cache`.

        K and V have batch size B, or 1 if all B cuts belong to the same graph.
        """
        B, _, N, C = H.shape
        h = self.h

        def rms(H):
            return H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * C) + 1e-6)

        def split(x):
            return x.view(B, N, h, C // h).permute(0, 2, 1, 3).flatten(2)[:, :, None]  # (B, h, 1, N C/h)

        R = rms(H)
        W_q, W_k = self.qk.weight.chunk(2)
        q = split(nn.functional.linear(R, W_q))
        own = (q * split(nn.functional.linear(R, W_k) * pi)).sum(3, keepdim=True) / (C // h) ** 0.5 * split(self.v(R))
        if len(K) == 1:  # one matrix product for all cuts of the graph
            q = q.permute(2, 1, 0, 3)
        m = (q @ K.transpose(2, 3) / (C // h) ** 0.5) @ V
        if len(K) == 1:
            m = m.permute(2, 1, 0, 3)
        m = (own + m).view(B, h, N, C // h).permute(0, 2, 1, 3).flatten(2)[:, None]
        H = H + self.o(m)
        return H + self.f2(torch.tanh(self.f1(rms(H))))

    def cache(self, H, pi, n):
        """Keys (times pi) and values of the mode tokens H, for `cut_step`."""
        B, K, N, C = H.shape
        R = H / torch.sqrt((H * H).sum((2, 3), keepdim=True) / (n * C) + 1e-6)
        split = lambda x: x.view(B, K, N, self.h, C // self.h).permute(0, 3, 1, 2, 4).flatten(3)
        return split(nn.functional.linear(R, self.qk.weight.chunk(2)[1]) * pi), split(self.v(R))


class SCT(nn.Module):
    """Three forms of attention between the cut and the modes:

    default        every token attends to every token, and every pass starts from the true modes;
    shared=True    the modes attend only to each other, so they do not depend on the cut and are computed once per
                   graph, for all cuts and all passes;
    carry=True     as the default, but a pass starts from the mode tokens that the previous pass returned.
    """

    def __init__(self, modes=24, channels=16, heads=4, layers=3, shared=False, carry=False):
        super().__init__()
        assert not (shared and carry)
        self.config = dict(modes=modes, channels=channels, heads=heads, layers=layers, shared=shared, carry=carry)
        self.shared, self.carry = shared, carry
        self.E = nn.Parameter(0.3 * torch.randn(3, channels))
        self.c = nn.Parameter(0.3 * torch.randn(channels))
        self.w_out = nn.Parameter(0.02 * torch.randn(channels))
        self.layers = nn.ModuleList(Layer(channels, heads) for _ in range(layers))

    def context(self, lam, V, pi, n=None):
        """What all passes on a graph have in common: the mode tokens (B, K, N, C), or with shared=True the keys and
        values that they give in every layer."""
        e = torch.stack([torch.ones_like(lam), lam.sqrt(), (lam[:, :1] / lam).sqrt()], -1) @ self.E
        H = V.transpose(1, 2)[..., None] * e[:, :, None]
        if not self.shared:
            return H
        n = (torch.full_like(pi[:, 0], pi.shape[1]) if n is None else n).view(-1, 1, 1, 1)
        pi, out = pi[:, None, :, None], []
        for i, layer in enumerate(self.layers):
            out.append(layer.cache(H, pi, n))
            if i < len(self.layers) - 1:
                H = layer(H, pi, n)
        return out

    def forward(self, s, context, pi, n=None):
        """s: (B, N) cut token; pi: (B, N). Graphs may be padded with zero rows; n: (B,) then gives the true sizes.

        Returns z and the context for the next pass, which differs from the given one only if carry=True.
        """
        n = torch.full_like(s[:, 0], s.shape[1]) if n is None else n
        n = n.view(-1, 1, 1, 1)
        H = (s[..., None] * self.c)[:, None]
        if self.shared:
            for layer, (K, V) in zip(self.layers, context):
                H = layer.cut_step(H, pi[:, None, :, None], n, K, V)
            return s + H[:, 0] @ self.w_out, context
        H = torch.cat([H, context.expand(len(s), -1, -1, -1)], 1)
        for i, layer in enumerate(self.layers):
            H = layer(H, pi[:, None, :, None], n, last=not self.carry and i == len(self.layers) - 1)
        return s + H[:, 0] @ self.w_out, H[:, 1:] if self.carry else context


def soft_cut(z, pi, beta):
    """y = sigmoid(beta * norm(z)), with zero mean and unit variance under pi."""
    z = z - (pi * z).sum(1, keepdim=True)
    return torch.sigmoid(beta * z / torch.sqrt((pi * z * z).sum(1, keepdim=True) + 1e-12))


def save(model, path, **info):
    torch.save({"config": model.config, "variant": getattr(model, "variant", None), "state": model.state_dict(), "info": info}, path)


def load(path, device="cpu"):
    d = torch.load(path, map_location=device, weights_only=True)
    if d.get("variant"):
        from .variants import VARIANTS
        model = VARIANTS[d["variant"]](**d["config"]).to(device)
        model.variant = d["variant"]
    else:
        model = SCT(**d["config"]).to(device)
    model.load_state_dict(d["state"])
    return model.eval()
