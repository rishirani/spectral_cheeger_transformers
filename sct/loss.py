import torch


def expected_ncut(y, A, d):
    """Expected-normalized-cut loss of Nazi et al. (2019) for two parts. y, d: (B, N); A: (B, N, N) dense."""
    vol, g = d.sum(1), (d * y).sum(1)
    yAy = (y * torch.bmm(A, y[..., None])[..., 0]).sum(1)
    return vol * (g - yAy) / (g * (vol - g))
