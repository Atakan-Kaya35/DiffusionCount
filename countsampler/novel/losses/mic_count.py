"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║  ★ NOVEL ★  METHOD M: Make It Count's instance count, made differentiable        ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  Exact MIC count (no gradient; mirrors github.com/Litalby1/make-it-count,        ║
║  pipeline/mask_extraction/dbscan_mask_extract.py and utils_masks.py):            ║
║    ā   = object token's cross-attention (last sub-token), averaged over layers   ║
║    F   = {ā > Otsu(ā)}                                                           ║
║    W   = ½(S + Sᵀ) of one self-attention layer, rows/cols outside F zeroed       ║
║    DBSCAN(rows of W, metric=cosine, min_samples), ε ∈ grid picked by silhouette  ║
║    drop clusters < min_cluster_size, drop clusters whose blobs are all small     ║
║    count = number of clusters                                                    ║
║  Soft count (with gradient, same ε and thresholds):                              ║
║    A_ij = σ((cos(W_i, W_j) − (1 − ε)) / s_a)          soft ε-neighbourhood       ║
║    u_i  = σ((Σ_j A_ij − min_samples) / s_d)           soft core points           ║
║    A′   = u_i u_j A_ij (no self-loops)                core-point graph           ║
║    k̂    = Σ σ((τ − λ_i)/T), λ = eig of normalised Laplacian of A′  (# components)║
║  Thresholds are in tokens of the attention grid (MIC used 32×32 = 1024 tokens).  ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .spectral import normalized_laplacian, soft_count


@dataclass
class MICParams:
    eps_grid: tuple[float, ...] = tuple(np.round(np.arange(0.10, 0.20, 0.01), 2))  # MIC: arange(0.1, 0.2, 0.01)
    min_samples: int = 10          # MIC (1024 tokens): 10
    min_cluster_size: int = 15     # MIC: 15
    min_blob_size: int = 10        # MIC: 10
    sim_temp: float = 0.02         # s_a, soft ε-neighbourhood
    core_temp: float = 0.5         # s_d, soft core points (in neighbours)
    tau: float = 0.1               # near-zero eigenvalue threshold
    T: float = 0.02                # soft-count temperature (σ(τ/T) ≈ 0.993 per component)
    ridge: float = 0.2             # absolute degree ridge, in neighbours: isolates weak (non-core) pixels


# ------------------------------------------------------------------------------ masks and affinity
@torch.no_grad()
def otsu_threshold(x: torch.Tensor, nbins: int = 256) -> torch.Tensor:
    """Per-row Otsu threshold of x [B, N] (same algorithm as skimage.filters.threshold_otsu)."""
    out = []
    for row in x.detach().float().cpu().numpy():
        lo, hi = float(row.min()), float(row.max())
        if hi <= lo:
            out.append(lo)
            continue
        hist, edges = np.histogram(row, bins=nbins, range=(lo, hi))
        centers = (edges[:-1] + edges[1:]) / 2
        hist = hist.astype(np.float64)
        w1 = np.cumsum(hist)
        w2 = np.cumsum(hist[::-1])[::-1]
        m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-12)
        m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
        var12 = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
        out.append(float(centers[int(np.argmax(var12))]))
    return torch.tensor(out, device=x.device, dtype=x.dtype)


def masked_symmetric_attention(S: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    """W = ½(S + Sᵀ) with rows and columns outside the foreground zeroed. S [B, N, N], fg [B, N] bool."""
    m = fg.to(S.dtype)
    W = S * m[:, :, None] * m[:, None, :]
    return 0.5 * (W + W.transpose(1, 2))


# ------------------------------------------------------------------------------ exact MIC count
def _dbscan_labels(X: np.ndarray, eps: float, p: MICParams) -> tuple[np.ndarray, int]:
    from sklearn.cluster import DBSCAN

    labels = DBSCAN(eps=eps, min_samples=p.min_samples, metric="cosine").fit(X).labels_.copy()
    n = len(set(labels)) - (1 if -1 in labels else 0)
    for i in range(n):                                   # MIC: drop clusters smaller than min_cluster_size
        if (labels == i).sum() < p.min_cluster_size:
            labels[labels == i] = -1
    for new, old in enumerate(sorted(c for c in set(labels) if c != -1)):
        labels[labels == old] = new
    return labels, len(set(labels)) - (1 if -1 in labels else 0)


def _remove_sparse_blobs(labels: np.ndarray, grid: tuple[int, int], min_blob: int) -> tuple[np.ndarray, int]:
    """MIC: drop a cluster if every spatially connected piece of it is smaller than min_blob."""
    from scipy.ndimage import label as cc_label

    g = labels.reshape(grid).copy()
    for cid in [c for c in np.unique(g) if c >= 0]:
        comp, num = cc_label(g == cid)
        if all((comp == i).sum() < min_blob for i in range(1, num + 1)):
            g[g == cid] = -1
    keep = [c for c in np.unique(g) if c >= 0]
    for new, old in enumerate(keep):
        g[g == old] = new
    return g.reshape(-1), len(keep)


@torch.no_grad()
def mic_hard_count(W: torch.Tensor, grid: tuple[int, int], p: MICParams) -> dict:
    """Exact MIC count for each sample of W [B, N, N] (already masked + symmetrised).

    Returns {"count": [B] long, "eps": [B] float, "labels": [B, N] long (−1 = noise/background)}.
    """
    from sklearn.metrics import silhouette_score

    counts, eps_best, all_labels = [], [], []
    for X in W.detach().float().cpu().numpy():
        scores = []
        for e in p.eps_grid:
            labels, n = _dbscan_labels(X, float(e), p)
            scores.append(silhouette_score(X, labels, metric="cosine") if n > 1 else 0.0)
        best = float(p.eps_grid[int(np.argmax(scores))])
        labels, _ = _dbscan_labels(X, best, p)
        labels, n = _remove_sparse_blobs(labels, grid, p.min_blob_size)
        counts.append(n)
        eps_best.append(best)
        all_labels.append(labels)
    dev = W.device
    return {"count": torch.tensor(counts, device=dev), "eps": torch.tensor(eps_best, device=dev),
            "labels": torch.tensor(np.stack(all_labels), device=dev)}


# ------------------------------------------------------------------------------ soft (differentiable) count
def mic_soft_count(W: torch.Tensor, fg: torch.Tensor, eps: torch.Tensor, p: MICParams) -> dict:
    """Differentiable surrogate of the MIC count. W [B, N, N] (masked + symmetrised, with grad),
    fg [B, N] bool, eps [B] (from mic_hard_count, no grad). Returns k_hat [B] (float64) and diagnostics."""
    m = fg.double()
    f = torch.nn.functional.normalize(W.double(), dim=-1)               # zero rows stay zero
    C = f @ f.transpose(1, 2)                                            # cosine similarity
    thr = (1.0 - eps.double())[:, None, None]
    A = torch.sigmoid((C - thr) / p.sim_temp) * m[:, :, None] * m[:, None, :]
    deg = A.sum(dim=-1)                                                  # includes the point itself, like sklearn
    u = torch.sigmoid((deg - p.min_samples) / p.core_temp) * m           # soft core points
    eye = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
    Ac = A * u[:, :, None] * u[:, None, :] * (1.0 - eye)
    lam = torch.linalg.eigvalsh(normalized_laplacian(Ac, fg, p.ridge, "absolute"))
    return {"k_hat": soft_count(lam, p.tau, p.T), "n_core": u.sum(-1), "eigvals": lam}
