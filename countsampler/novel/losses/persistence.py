"""Differentiable 0-dimensional persistent homology (β₀) loss on a soft object mask.

The superlevel filtration of a mask m ∈ [0,1]^{H×W} adds pixels in decreasing m. Each connected
component is born at its brightest pixel and dies (elder rule) at the pixel where it merges into an
older one. A clean image with n objects has n long bars (born near 1, dying near 0) and no others.

The pairing (which pixel births / kills which bar) is computed without gradients by union-find;
the loss then indexes m at those pixels, so gradients flow into m (the standard TopoLoss trick,
Hu et al. 2019; Clough et al. 2020). For target count n:

    L = Σ_{i<n} (1 - pers_i)  +  Σ_{i≥n} pers_i ,   pers = m[birth] - m[death]

with bars sorted by persistence. The oldest bar never dies; its death value is taken as 0.
"""
from __future__ import annotations

import numpy as np
import torch


def _bars(m: np.ndarray) -> list[tuple[int, int]]:
    """(birth_idx, death_idx) per component of the 4-connected superlevel filtration; death -1 = never."""
    h, w = m.shape
    flat = m.ravel()
    order = np.argsort(-flat, kind="stable")
    parent = np.full(flat.size, -1, dtype=np.int64)  # -1 = not yet added
    birth = np.zeros(flat.size, dtype=np.int64)      # root -> birth pixel
    rank = np.empty(flat.size, dtype=np.int64); rank[order] = np.arange(flat.size)  # ties: earlier = elder

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    bars = []
    for p in order:
        p = int(p)
        parent[p] = p
        birth[p] = p
        r, c = divmod(p, w)
        for q in ((p - w) if r > 0 else -1, (p + w) if r < h - 1 else -1,
                  (p - 1) if c > 0 else -1, (p + 1) if c < w - 1 else -1):
            if q < 0 or parent[q] < 0:
                continue
            a, b = find(p), find(q)
            if a == b:
                continue
            # elder rule: the component with the lower birth value dies here
            if rank[birth[a]] > rank[birth[b]]:
                a, b = b, a
            if birth[b] != p:  # a zero-length bar (p itself) is not recorded
                bars.append((int(birth[b]), p))
            parent[b] = a
    roots = {find(int(p)) for p in order}
    bars += [(int(birth[r]), -1) for r in roots]
    return bars


def persistence(m: torch.Tensor) -> torch.Tensor:
    """Persistence values (differentiable in m) of one (H,W) mask, sorted descending."""
    bars = _bars(m.detach().float().cpu().numpy())
    flat = m.reshape(-1)
    b = torch.tensor([x for x, _ in bars], device=m.device)
    d = torch.tensor([max(y, 0) for _, y in bars], device=m.device)
    alive = torch.tensor([y < 0 for _, y in bars], device=m.device)
    pers = flat[b] - torch.where(alive, torch.zeros_like(flat[d]), flat[d])
    return pers.sort(descending=True).values


def betti0_loss(masks: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of the β₀ loss; masks (B,H,W) in [0,1], counts (B,)."""
    losses = []
    for m, n in zip(masks, counts.tolist()):
        p = persistence(m)
        n = int(n)
        losses.append((1 - p[:n]).sum() + p[n:].sum())
    return torch.stack(losses).mean()


def hard_betti0(mask: torch.Tensor, thresh: float = 0.5, min_pers: float = 0.5) -> int:
    """Number of bars with persistence ≥ min_pers that are born above thresh (a robust count)."""
    m = mask.detach().float()
    bars = _bars(m.cpu().numpy())
    flat = m.reshape(-1).cpu().numpy()
    return sum(1 for b, d in bars if flat[b] > thresh and flat[b] - (flat[d] if d >= 0 else 0.0) >= min_pers)
