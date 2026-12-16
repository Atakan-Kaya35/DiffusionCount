"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║  ★ NOVEL ★  PATCH-TRANSFORMER NOISE SAMPLER (Method M, run 5+). Sees ε and n.    ║
╠══════════════════════════════════════════════════════════════════════════════════╣
║  READ   the whole noise: ε [C, 64, 64] → P×P patches (P = 8 → 64 tokens of C·P²) ║
║         → Linear → width D; positions: relative-offset attention bias (default,   ║
║         translation-equivariant), absolute sin-cos, or none; QK-norm attention   ║
║  COUNT  n → [SinEnc(log n), log n, n/scale] → MLP → c (D); adaLN-Zero: c sets     ║
║         shift / scale / gate of every attention and MLP sub-layer (DiT-style)    ║
║  MIX    `depth` transformer blocks: every patch attends to every other patch     ║
║  WRITE  per token → Linear (zero-init) → its (P/k)×(P/k) cells of the COARSE band ║
║         (k = pool = 4) → δ [C, 16, 16]; × s(n) = softplus(MLP(log n)) strength    ║
║  z = ε + Up_k(MM(η + δ) − η)/k   only the coarse band changes (finer bands fooled ║
║     the detector); moment matching (default on) and a bias-free head stop the     ║
║     constant-shift shortcut (one fixed mean shift for every noise, seen without). ║
║  Zero-initialised output: z = ε at step 0.                                       ║
╚══════════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lowband import moment_match, split_bands
from .shared import sinusoidal_count_encoding


def sincos_2d(grid: int, dim: int) -> torch.Tensor:
    """Fixed 2-D sin-cos position embedding [grid*grid, dim] (half the channels for y, half for x)."""
    if dim % 4:
        raise ValueError("width must be divisible by 4")
    q = dim // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float32) / q))
    ys, xs = torch.meshgrid(torch.arange(grid, dtype=torch.float32), torch.arange(grid, dtype=torch.float32),
                            indexing="ij")

    def emb(p):
        a = p.flatten()[:, None] * omega[None, :]
        return torch.cat([a.sin(), a.cos()], dim=1)

    return torch.cat([emb(ys), emb(xs)], dim=1)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale[:, None]) + shift[:, None]


class RelPosBias(nn.Module):
    """Learned per-head bias for every 2-D offset (dy, dx) between tokens (Swin-style). Translation-equivariant:
    it tells attention how far apart two patches are, never where a patch is."""

    def __init__(self, heads: int, max_grid: int = 32):
        super().__init__()
        self.heads, self.max_grid = heads, max_grid
        self.table = nn.Parameter(torch.zeros(heads, 2 * max_grid - 1, 2 * max_grid - 1))
        nn.init.trunc_normal_(self.table, std=0.02)
        self._idx: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, grid: int) -> torch.Tensor:
        if grid not in self._idx:
            ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
            ys, xs = ys.flatten(), xs.flatten()
            self._idx[grid] = (ys[:, None] - ys[None, :] + self.max_grid - 1,
                               xs[:, None] - xs[None, :] + self.max_grid - 1)
        dy, dx = self._idx[grid]
        return self.table[:, dy.to(self.table.device), dx.to(self.table.device)]          # [heads, T, T]


class Attention(nn.Module):
    """Multi-head self-attention with optional QK-norm (RMS-normalised queries/keys: bounded logits, a standard
    stabiliser for transformer training) and an additive relative-position bias."""

    def __init__(self, dim: int, heads: int, qk_norm: bool = True):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
            self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)

    def forward(self, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).reshape(B, T, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        mask = None if bias is None else bias[None].to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class AdaLNBlock(nn.Module):
    """Pre-norm transformer block with adaLN-Zero conditioning (gates start at 0 → identity)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float, cond_dim: int, qk_norm: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads, qk_norm)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 6 * dim))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), s1, sc1)
        x = x + g1[:, None] * self.attn(h, bias)
        x = x + g2[:, None] * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x


class PatchTransformerSampler(nn.Module):
    """z_n = ε + Up_k(s(n)·δ(ε, n))/k with δ written on the coarse band only. Inputs: the noise and n."""

    def __init__(self, latent_channels: int = 4, patch: int = 8, pool: int = 4,
                 width: int = 256, depth: int = 6, heads: int = 4, mlp_ratio: float = 4.0,
                 count_embed_dim: int = 64, count_embed_max_freq: float = 4.0, count_scale: float = 10.0,
                 cond_layers: int = 4, cond_hidden: int = 256, moment_match: bool = True, w: float = 1.0,
                 pos: str = "rel", qk_norm: bool = True, cond_tokens: bool = True, input: str = "full",
                 stem: str = "linear", stem_layers: int = 2, head_experts: int = 1, mix_temp: float = 1.0,
                 routing: str = "learned", n_max: int = 10):
        super().__init__()
        if patch % pool:
            raise ValueError("sampler.patch must be divisible by sampler.pool")
        self.C, self.patch, self.pool, self.width = int(latent_channels), int(patch), int(pool), int(width)
        self.cells = self.patch // self.pool                                 # coarse cells per token side (2)
        # input: "full" = tokens are P×P patches of the whole noise (75 % of their energy is fine texture the
        # sampler cannot edit); "coarse" = tokens are cells×cells blocks of the coarse 16×16 band only -- the
        # same input the working conv sampler reads (patch: 4 → 1 cell per token → 256 tokens)
        if input not in ("full", "coarse"):
            raise ValueError("sampler.input must be full or coarse")
        self.input = input
        self._pos: dict[int, torch.Tensor] = {}                              # 2-D position embedding per grid size
        # pos: "abs" = fixed sin-cos added to tokens (lets the head paint ONE fixed pattern for every noise --
        # observed); "rel" = relative-offset attention bias per block (translation-equivariant); "none"
        if pos not in ("abs", "rel", "none"):
            raise ValueError("sampler.pos must be abs, rel or none")
        self.pos_mode = pos
        self.moment_match, self.w = bool(moment_match), float(w)
        self.count_embed_dim, self.count_embed_max_freq = int(count_embed_dim), float(count_embed_max_freq)
        self.count_scale = float(count_scale)
        # stem: "linear" = one Linear per token; "conv" = hybrid (CvT / early-convolution ViT): stem_layers 3x3
        # convs on the coarse band produce one width-dim token per coarse cell (needs input: coarse, patch = pool)
        if stem not in ("linear", "conv"):
            raise ValueError("sampler.stem must be linear or conv")
        if stem == "conv" and (input != "coarse" or self.cells != 1):
            raise ValueError("sampler.stem: conv needs input: coarse and patch == pool (one token per coarse cell)")
        self.stem = stem
        if stem == "conv":
            convs: list[nn.Module] = [nn.Conv2d(self.C, width, 3, padding=1)]
            for _ in range(max(stem_layers - 1, 0)):
                convs += [nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)]
            self.embed = nn.Sequential(*convs)
        else:
            self.embed = nn.Linear(self.C * (self.patch ** 2 if input == "full" else self.cells ** 2), width)
        layers: list[nn.Module] = [nn.Linear(count_embed_dim + 2, cond_hidden), nn.SiLU()]
        for _ in range(max(cond_layers - 2, 0)):
            layers += [nn.Linear(cond_hidden, cond_hidden), nn.SiLU()]
        layers.append(nn.Linear(cond_hidden, width))
        self.cond_mlp = nn.Sequential(*layers)
        # cond_tokens: n is also ADDED to every token (ordinary init, so n changes the features from step 0;
        # with adaLN-Zero alone n has no influence at init and the shared, n-free edit wins first -- observed)
        self.cond_tok = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width)) if cond_tokens else None
        self.blocks = nn.ModuleList([AdaLNBlock(width, heads, mlp_ratio, width, qk_norm) for _ in range(depth)])
        self.rel = nn.ModuleList([RelPosBias(heads) for _ in range(depth)]) if pos == "rel" else None
        self.norm_out = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada_out = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        # no bias: a bias is a constant edit shared by every noise -- the shortcut an earlier run took
        # head_experts = K > 1: K edit experts mixed by softmax(mix(n)/T) -- an n-routed mixture-of-experts head.
        # Each expert's gradient is scaled by how much n selects it, so experts specialise by count (every
        # transformer so far ended with one edit for all n). K = 1: the plain head.
        self.K = int(head_experts)
        self.mix_temp = float(mix_temp)
        self.head = nn.Linear(width, self.K * self.C * self.cells ** 2, bias=False)
        nn.init.zeros_(self.head.weight)                                     # zero-init: δ = 0 at step 0
        # routing: "learned" = softmax(mix(n)/T) (v9: collapsed to 2 experts, n = 1-2 vs 3-10);
        # "rbf" = FIXED overlapping Gaussian bumps over log n (centres evenly spaced on [0, log n_max]): expert k only
        # learns from counts near its centre, neighbours share, and the routing cannot collapse -- a graded use of n
        if routing not in ("learned", "rbf"):
            raise ValueError("sampler.routing must be learned or rbf")
        self.routing = routing
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.K)) if (self.K > 1 and routing == "learned") else None
        if self.K > 1 and routing == "rbf":
            self.register_buffer("rbf_centres", torch.linspace(0.0, math.log(n_max), self.K), persistent=False)
            self.rbf_width = math.log(n_max) / max(self.K - 1, 1)
        nn.init.zeros_(self.ada_out[1].weight)
        nn.init.zeros_(self.ada_out[1].bias)
        # explicit edit strength per n: s(n) = softplus(MLP(log n)), initialised to 1
        self.strength = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.strength[2].weight)
        nn.init.constant_(self.strength[2].bias, math.log(math.e - 1))      # softplus⁻¹(1)

    def condition(self, n: torch.Tensor) -> torch.Tensor:
        nf = n.float().clamp_min(1.0)
        enc = sinusoidal_count_encoding(n, self.count_embed_dim, self.count_embed_max_freq)
        raw = torch.stack([torch.log(nf), nf / self.count_scale], dim=-1)
        return self.cond_mlp(torch.cat([enc, raw], dim=-1))

    def edit_strength(self, n: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.strength(torch.log(n.float().clamp_min(1.0))[:, None]))[:, 0]

    def delta(self, eps: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
        """Coarse-band edit [B, C, size/pool, size/pool] (before the strength s(n))."""
        B, K = eps.shape[0], self.cells
        src, P = (eps, self.patch) if self.input == "full" else (split_bands(eps, self.pool)[0], K)
        if src.shape[-1] % P or src.shape[-2] != src.shape[-1]:
            raise ValueError(f"input {tuple(src.shape[-2:])} must be square and divisible by {P}")
        G = src.shape[-1] // P                                               # tokens per side (64/8 = 8)
        if self.stem == "conv":
            x = self.embed(src).flatten(2).transpose(1, 2)                     # [B, G*G, width]
        else:
            tok = src.reshape(B, self.C, G, P, G, P).permute(0, 2, 4, 1, 3, 5).reshape(B, G * G, self.C * P * P)
            x = self.embed(tok)
        if self.pos_mode == "abs":
            if G not in self._pos:
                self._pos[G] = sincos_2d(G, self.width)
            x = x + self._pos[G].to(device=tok.device, dtype=tok.dtype)[None]
        c = self.condition(n)
        if self.cond_tok is not None:
            x = x + self.cond_tok(c)[:, None]
        for i, blk in enumerate(self.blocks):
            x = blk(x, c, self.rel[i](G) if self.rel is not None else None)
        shift, scale = self.ada_out(c).chunk(2, dim=-1)
        out = self.head(modulate(self.norm_out(x), shift, scale))          # [B, G*G, E*C*K*K]
        a = None
        if self.mix is not None:
            a = torch.softmax(self.mix(c) / self.mix_temp, dim=-1)               # [B, E] expert weights per n
        elif self.K > 1:
            ln = torch.log(n.float().clamp_min(1.0))[:, None]
            a = torch.softmax(-((ln - self.rbf_centres[None]) / self.rbf_width) ** 2, dim=-1)
        if a is not None:
            out = (out.reshape(B, G * G, self.K, -1) * a[:, None, :, None]).sum(2)
        return out.reshape(B, G, G, self.C, K, K).permute(0, 3, 1, 4, 2, 5).reshape(B, self.C, G * K, G * K)

    def forward(self, eps: torch.Tensor, n: torch.Tensor, c_bar: torch.Tensor | None = None) -> torch.Tensor:
        """eps [B, C, H, W], n [B]. `c_bar` is accepted for interface compatibility and IGNORED."""
        low, _ = split_bands(eps, self.pool)
        d = self.delta(eps, n) * self.edit_strength(n)[:, None, None, None]
        new_low = low + self.w * d
        if self.moment_match:
            new_low = moment_match(new_low, low)
        return eps + F.interpolate(new_low - low, scale_factor=self.pool, mode="nearest") / self.pool


def build_patch_sampler(scfg, latent_channels: int) -> PatchTransformerSampler:
    return PatchTransformerSampler(
        latent_channels=latent_channels, patch=int(scfg.get("patch", 8)), pool=int(scfg.get("pool", 4)), width=int(scfg.get("width", 256)),
        depth=int(scfg.get("depth", 6)), heads=int(scfg.get("heads", 4)),
        mlp_ratio=float(scfg.get("mlp_ratio", 4.0)), count_embed_dim=int(scfg.get("count_embed_dim", 64)),
        count_embed_max_freq=float(scfg.get("count_embed_max_freq", 4.0)),
        count_scale=float(scfg.get("count_scale", 10.0)), cond_layers=int(scfg.get("cond_layers", 4)),
        cond_hidden=int(scfg.get("cond_hidden", 256)), moment_match=bool(scfg.get("moment_match", True)),
        w=float(scfg.get("w", 1.0)), pos=str(scfg.get("pos", "rel")), qk_norm=bool(scfg.get("qk_norm", True)),
        cond_tokens=bool(scfg.get("cond_tokens", True)), input=str(scfg.get("input", "full")),
        stem=str(scfg.get("stem", "linear")), stem_layers=int(scfg.get("stem_layers", 2)),
        head_experts=int(scfg.get("head_experts", 1)), mix_temp=float(scfg.get("mix_temp", 1.0)),
        routing=str(scfg.get("routing", "learned")), n_max=int(scfg.get("n_max", 10)))
