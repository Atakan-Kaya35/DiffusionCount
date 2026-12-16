"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║  ★ NOVEL ★  LOW-BAND NOISE SAMPLER (Method M). Sees ONLY the noise and n.        ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  1. Split the base noise into a small noise and fine detail (fixed, exact):      ║
║        η = k·AvgPool_k(ε)          [C, H/k, W/k]  exactly N(0, I)                ║
║        r = ε − Up_k(η)/k           fine detail, independent of η, never read     ║
║     Sampling ε and splitting it is the same as sampling η and r separately.      ║
║  2. A FiLM conv net edits the small noise:  η′ = η + w·δ(η, n); n enters via an  ║
║     MLP (sampler.cond_layers deep) and FiLM in every block                       ║
║  3. Moment matching: each channel of η′ keeps the mean/std of the seed's η.      ║
║  4. Back to full resolution:  z_n = Up_k(η′)/k + r  =  ε + Up_k(η′ − η)/k        ║
║  The sampler gets no text: the object only reaches SDXL through its prompt.      ║
║  Zero-initialised head: δ = 0 at step 0, so z_n = ε (the frozen baseline).       ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .shared import sinusoidal_count_encoding


def split_bands(eps: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ε -> (η, r) with ε = Up_k(η)/k + r. For ε ~ N(0, I), η ~ N(0, I) and r is independent of η."""
    low = F.avg_pool2d(eps, k) * k
    return low, eps - F.interpolate(low, scale_factor=k, mode="nearest") / k


def low_band(z: torch.Tensor, k: int) -> torch.Tensor:
    """The small noise inside z (works on [..., C, H, W])."""
    shape = z.shape
    low = F.avg_pool2d(z.reshape(-1, *shape[-3:]), k) * k
    return low.reshape(*shape[:-2], *low.shape[-2:])


def moment_match(x: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per sample and channel, give x the spatial mean and std of ref. Identity when x == ref."""
    mx, sx = x.mean(dim=(-2, -1), keepdim=True), x.std(dim=(-2, -1), keepdim=True)
    mr, sr = ref.mean(dim=(-2, -1), keepdim=True), ref.std(dim=(-2, -1), keepdim=True)
    return (x - mx) / (sx + eps) * sr + mr


class FiLMConv(nn.Module):
    """h + Conv_dilated(SiLU(GN(h)·(1+γ) + β)), with (γ, β) = Linear(cond)."""

    def __init__(self, ch: int, cond_dim: int, dilation: int, groups: int = 8):
        super().__init__()
        self.norm = nn.GroupNorm(min(groups, ch), ch)
        self.film = nn.Linear(cond_dim, 2 * ch)
        self.conv = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x = self.norm(h) * (1 + gamma[..., None, None]) + beta[..., None, None]
        return h + self.conv(F.silu(x))


class FiLMAttention(nn.Module):
    """Global self-attention over the coarse cells, FiLM-conditioned on n like the conv blocks:
    h + gate · Attn(GN(h)·(1+γ) + β) with a relative-position bias and QK-norm. The gate starts at 0, so adding
    these blocks to the working conv sampler leaves it unchanged at init."""

    def __init__(self, ch: int, cond_dim: int, heads: int = 4, groups: int = 8, mlp_ratio: float = 2.0,
                 gate_init: float = 0.0):
        super().__init__()
        from .patch_sampler import Attention, RelPosBias

        self.norm = nn.GroupNorm(min(groups, ch), ch)
        self.film = nn.Linear(cond_dim, 2 * ch)
        self.attn = Attention(ch, heads, qk_norm=True)
        self.rel = RelPosBias(heads)
        self.norm2 = nn.GroupNorm(min(groups, ch), ch)
        self.mlp = nn.Sequential(nn.Linear(ch, int(ch * mlp_ratio)), nn.GELU(approximate="tanh"),
                                 nn.Linear(int(ch * mlp_ratio), ch))
        # gate_init 0: scalar gates start closed (they open only ~lr per step -- too slow, seen in v6);
        # gate_init 1: open gates with ZERO-INIT output projections instead (the branch still adds nothing at
        # step 0, but its weights train at the normal rate -- the usual zero-init-residual recipe)
        self.gate = nn.Parameter(torch.full((2,), float(gate_init)))
        if gate_init != 0:
            for lin in (self.attn.proj, self.mlp[-1]):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, C, H, W = h.shape
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        x = self.norm(h) * (1 + gamma[..., None, None]) + beta[..., None, None]
        t = x.flatten(2).transpose(1, 2)                                     # [B, H*W, C]
        a = self.attn(t, self.rel(H)).transpose(1, 2).reshape(B, C, H, W)
        h = h + self.gate[0] * a
        m = self.mlp(self.norm2(h).flatten(2).transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
        return h + self.gate[1] * m


class LowBandSampler(nn.Module):
    """z_n = ε + w·Up_k(MomentMatch(η + δ(η, n)) − η)/k. Inputs: the noise and n only."""

    def __init__(self, latent_channels: int = 4, pool: int = 4, channels: int = 64, dilations=(1, 2, 4),
                 cond_dim: int = 128, count_embed_dim: int = 64, count_embed_max_freq: float = 4.0,
                 count_scale: float = 10.0, moment_match: bool = True, w: float = 1.0, groups: int = 8,
                 cond_layers: int = 2, cond_hidden: int | None = None, attn_layers: int = 0, attn_heads: int = 4,
                 attn_gate_init: float = 0.0):
        super().__init__()
        self.pool = int(pool)
        self.w = float(w)
        self.moment_match = bool(moment_match)
        self.count_embed_dim = int(count_embed_dim)
        self.count_embed_max_freq = float(count_embed_max_freq)
        self.count_scale = float(count_scale)
        # count MLP: cond_layers Linear layers with SiLU between them (2 = the original Linear·SiLU·Linear)
        hidden = int(cond_hidden or cond_dim)
        if cond_layers < 2:
            raise ValueError("sampler.cond_layers must be >= 2")
        layers: list[nn.Module] = [nn.Linear(count_embed_dim + 2, hidden), nn.SiLU()]
        for _ in range(cond_layers - 2):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, cond_dim))
        self.cond_mlp = nn.Sequential(*layers)
        self.conv_in = nn.Conv2d(latent_channels, channels, 3, padding=1)
        self.blocks = nn.ModuleList([FiLMConv(channels, cond_dim, int(d), groups) for d in dilations])
        # attn_layers: global attention blocks after the convs (hybrid; 0 = the original conv sampler)
        self.attn_blocks = nn.ModuleList([FiLMAttention(channels, cond_dim, attn_heads, groups, gate_init=attn_gate_init)
                                          for _ in range(int(attn_layers))])
        self.norm_out = nn.GroupNorm(min(groups, channels), channels)
        self.conv_out = nn.Conv2d(channels, latent_channels, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)  # δ = 0 at step 0 → z_n = ε
        nn.init.zeros_(self.conv_out.bias)

    def condition(self, n: torch.Tensor) -> torch.Tensor:
        """[SinEnc(log n), log n, n / count_scale] → MLP. n is the only conditioning input."""
        nf = n.float().clamp_min(1.0)
        enc = sinusoidal_count_encoding(n, self.count_embed_dim, self.count_embed_max_freq)
        raw = torch.stack([torch.log(nf), nf / self.count_scale], dim=-1)
        return self.cond_mlp(torch.cat([enc, raw], dim=-1))

    def delta(self, low: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        cond = self.condition(n)
        h = self.conv_in(low)
        for blk in self.blocks:
            h = blk(h, cond)
        for blk in self.attn_blocks:
            h = blk(h, cond)
        return self.conv_out(F.silu(self.norm_out(h)))

    def forward(self, eps: torch.Tensor, n: torch.Tensor, c_bar: torch.Tensor | None = None) -> torch.Tensor:
        """eps [B, C, H, W], n [B]. `c_bar` is accepted for interface compatibility and IGNORED."""
        low, _ = split_bands(eps, self.pool)
        new_low = low + self.w * self.delta(low, n)
        if self.moment_match:
            new_low = moment_match(new_low, low)
        return eps + F.interpolate(new_low - low, scale_factor=self.pool, mode="nearest") / self.pool


def build_lowband_sampler(scfg, latent_channels: int) -> LowBandSampler:
    return LowBandSampler(
        latent_channels=latent_channels,
        pool=scfg.get("pool", 4),
        channels=scfg.get("channels", 64),
        dilations=tuple(scfg.get("dilations", (1, 2, 4))),
        cond_dim=scfg.get("cond_dim", 128),
        count_embed_dim=scfg.get("count_embed_dim", 64),
        count_embed_max_freq=scfg.get("count_embed_max_freq", 4.0),
        count_scale=scfg.get("count_scale", 10.0),
        moment_match=scfg.get("moment_match", True),
        w=scfg.get("w", 1.0),
        cond_layers=scfg.get("cond_layers", 2),
        cond_hidden=scfg.get("cond_hidden"),
        attn_layers=int(scfg.get("attn_layers", 0)),
        attn_heads=int(scfg.get("attn_heads", 4)),
        attn_gate_init=float(scfg.get("attn_gate_init", 0.0)),
    )


# ------------------------------------------------------------------------------ band losses / diagnostics
def band_anchor_loss(z: torch.Tensor, eps: torch.Tensor, k: int, delta: float) -> torch.Tensor:
    """Anchor on the small noise: E_ε Σ_n max(0, d_low(z_n, ε) − δ)², d_low = ‖η′ − η‖ / √D_low.

    z [Be, J, C, H, W], eps [Be, C, H, W]. The full-resolution L_anc cannot see this band
    (it holds only 1/k² of the noise energy), so the anchor is defined here instead.
    """
    d = band_distance(z, eps, k)
    return (F.relu(d - delta) ** 2).sum(dim=1).mean()


def band_distance(z: torch.Tensor, eps: torch.Tensor, k: int) -> torch.Tensor:
    diff = low_band(z - eps[:, None], k).flatten(2)
    return torch.sqrt(diff.pow(2).sum(-1) + 1e-12) / math.sqrt(diff.shape[-1])


@torch.no_grad()
def band_whiteness(z: torch.Tensor, k: int) -> dict[str, float]:
    """Neighbour correlations of the small noise in z (≈ 0 ± 0.065 for real noise at 16×16)."""
    low = low_band(z, k).flatten(0, -4)                                  # [N, C, h, w]
    x = (low - low.mean(dim=(-2, -1), keepdim=True)) / (low.std(dim=(-2, -1), keepdim=True) + 1e-8)
    ch = (x[..., :, :-1] * x[..., :, 1:]).mean(dim=(-2, -1))
    cv = (x[..., :-1, :] * x[..., 1:, :]).mean(dim=(-2, -1))
    return {"geom/low_corr_h": ch.mean().item(), "geom/low_corr_v": cv.mean().item(),
            "geom/low_corr_abs_max": torch.maximum(ch.abs(), cv.abs()).max().item()}


def whiteness_loss(z: torch.Tensor, k: int, lags=(1, 2), q: float = 2.0) -> tuple[torch.Tensor, dict[str, float]]:
    """Penalise correlations of the small noise that real Gaussian noise would not show.

    For each image and channel (standardised on the h×w grid): neighbour correlations at each lag, horizontally
    and vertically, and correlations between channels. Under independent N(0, 1) noise each statistic is about
    N(0, s²) with s = 1/√(#pairs); the loss is Σ ReLU(|ρ|/s − q)², averaged over images. z: [..., C, H, W].
    """
    low = low_band(z, k).flatten(0, -4)                                      # [N, C, h, w]
    x = (low - low.mean(dim=(-2, -1), keepdim=True)) / (low.std(dim=(-2, -1), keepdim=True) + 1e-8)
    n_img, c, h, w = x.shape
    terms, worst = [], 0.0
    for lag in lags:
        rh = (x[..., :, :-lag] * x[..., :, lag:]).mean(dim=(-2, -1))         # [N, C]
        rv = (x[..., :-lag, :] * x[..., lag:, :]).mean(dim=(-2, -1))
        terms += [rh * math.sqrt(h * (w - lag)), rv * math.sqrt((h - lag) * w)]   # in units of s
    iu = torch.triu_indices(c, c, offset=1, device=x.device)
    rc = torch.einsum("nchw,ndhw->ncd", x, x)[:, iu[0], iu[1]] / (h * w)    # [N, C(C-1)/2]
    terms.append(rc * math.sqrt(h * w))
    zscores = torch.cat([t.flatten(1) for t in terms], dim=1)                # [N, S]
    loss = (F.relu(zscores.abs() - q) ** 2).sum(dim=1).mean()
    with torch.no_grad():
        worst = zscores.abs().max().item()
    return loss, {"geom/white_z_max": worst, "geom/white_frac_over_q": (zscores.abs() > q).float().mean().item()}
