"""
╔══════════════════════════════════════════════════════════════════════════════════╗
║  ★ NOVEL ★  METHOD M objective                                                   ║
║  L_M = Σ λ_t L_t(OWLv2 on the decoded image: det/ocnt/bnd/pair/rank) + noise terms ║
║        [+ λ_cnt L_cnt(soft MIC count), only with method.mic.mode = loss]          ║
║  det: grounded count — frozen OWLv2 critic, rank hinge (losses/owl_count.py).     ║
║  cnt: Make It Count's count made differentiable (losses/mic_count.py). With       ║
║       mode = log (default) it is computed WITHOUT gradient and only logged, to    ║
║       compare with the OWLv2 count.                                              ║
║  Works for SD-Turbo and SDXL-Turbo (layers picked by grid, not hard-coded).      ║
║  Pair with the low-band sampler (novel/lowband.py), which sees only ε and n.     ║
╚══════════════════════════════════════════════════════════════════════════════════╝
Config: configs/method_m.yaml (SD-Turbo) + configs/method_m_sdxl.yaml (SDXL-Turbo overlay)
"""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from ...generator.attention import AttentionRequest, object_attention_map
from ..losses.mic_count import MICParams, masked_symmetric_attention, mic_hard_count, mic_soft_count, otsu_threshold
from ..losses.owl_count import (OwlCountCritic, OwlParams, balanced_rank_hinge, log_ratio_count_loss,
                                pairwise_order_loss)
from ..losses.spectral import count_loss
from ..lowband import band_anchor_loss, band_distance, band_whiteness, low_band, whiteness_loss
from .base import CountMethod


class MICCountMethod(CountMethod):
    name = "M"
    TERMS = ("cnt", "det", "ocnt", "bnd", "pair", "rank")
    EXTRA_TERMS = ("anc_low", "white", "ndiff", "shared")
    NOISE_TERMS = ("anc", "pri", "ord", "anc_low", "white", "ndiff", "shared")
    OWL_TERMS = ("det", "ocnt", "bnd", "pair", "rank")

    def __init__(self, cfg, generator, owl_critic=None):
        super().__init__(cfg, generator)
        mc = cfg.method.mic
        # ---- MIC (attention) count
        self.mic_mode = str(mc.get("mode", "log"))
        if self.mic_mode not in ("log", "loss", "off"):
            raise ValueError("method.mic.mode must be 'log', 'loss' or 'off'")
        self.self_layer = str(mc.self_layer)
        info = generator.attention_layers()
        if self.self_layer not in info or info[self.self_layer].kind != "self":
            raise ValueError(f"method.mic.self_layer '{self.self_layer}' is not a self-attention layer "
                             "(see scripts/list_layers.py)")
        self.grid = info[self.self_layer].grid
        cross = mc.get("cross_layers", "auto")
        if cross in (None, "auto"):
            cross = [n for n, li in info.items() if li.kind == "cross" and li.grid == self.grid]
        self.cross_layers = list(cross)
        eg = mc.get("eps_grid", [0.10, 0.20, 0.01])                    # [start, stop, step] like np.arange
        self.params = MICParams(
            eps_grid=tuple(np.round(np.arange(*[float(v) for v in eg]), 4)),
            min_samples=int(mc.get("min_samples", 10)), min_cluster_size=int(mc.get("min_cluster_size", 15)),
            min_blob_size=int(mc.get("min_blob_size", 10)), sim_temp=float(mc.get("sim_temp", 0.02)),
            core_temp=float(mc.get("core_temp", 0.5)), tau=float(mc.get("tau", 0.1)), T=float(mc.get("T", 0.02)),
            ridge=float(mc.get("ridge", 0.2)))
        self.eps_k = float(mc.get("eps_k", 0.1))
        self.huber_eta = float(mc.get("huber_eta", 0.5))
        self.min_foreground = int(mc.get("min_foreground", 8))
        # ---- OWLv2 (grounded) count
        oc = cfg.method.get("owl") or {}
        self.owl = None
        if owl_critic is not None:
            self.owl = owl_critic
        elif oc.get("enable", False):
            self.owl = OwlCountCritic(
                model_id=oc.get("model_id", "google/owlv2-base-patch16-ensemble"), device=generator.device,
                gradient_checkpointing=bool(oc.get("gradient_checkpointing", True)),
                params=OwlParams(**{k: oc[k] for k in OwlParams.__dataclass_fields__ if k in oc}))
        self.owl_noun = str(oc.get("query_noun", "object"))       # "object" = the singular noun of the prompt
        if self.owl is not None and generator.vae is not None and hasattr(generator.vae, "enable_gradient_checkpointing"):
            generator.vae.enable_gradient_checkpointing()          # decoding with gradient is memory-heavy
        self.cnt_c = float(oc.get("cnt_c", 0.5))
        self.cnt_kappa = float(oc.get("cnt_kappa", 0.5))
        self.pair_gamma = float(oc.get("pair_gamma", 0.5))
        active = {t for st in self.stages for t in st.terms}
        if active & set(self.OWL_TERMS) and self.owl is None:
            raise ValueError(f"stage terms {sorted(active & set(self.OWL_TERMS))} need method.owl.enable: true")
        if "cnt" in active and self.mic_mode != "loss":
            raise ValueError("stage term 'cnt' needs method.mic.mode: loss (mode 'log' only logs the MIC count)")
        # ---- noise anchor
        self.pool = int(cfg.sampler.get("pool", 4))
        self.band_delta = float(cfg.geometry.get("band_delta", 0.5))
        self.white_lags = tuple(int(v) for v in cfg.geometry.get("white_lags", [1, 2]))
        self.white_q = float(cfg.geometry.get("white_q", 2.0))
        # shortcut penalties (noise-only): ndiff = edits for two counts of the same noise must differ;
        # shared = an edit must not line up with the running mean edit for its n (a pattern used for every noise)
        self.ndiff_margin = float(cfg.geometry.get("ndiff_margin", 0.5))
        self.shared_momentum = float(cfg.geometry.get("shared_momentum", 0.99))
        self.cos_floor = float(cfg.geometry.get("cos_floor", 0.02))    # in d_low units: tiny edits get ~0 cosine
        self._edit_mean: dict[int, torch.Tensor] = {}
        self.last_vis: dict | None = None                              # for saving training images
        self.last_items: list[dict] | None = None                      # per-image records (per_image.jsonl)
        self.last_image_loss: torch.Tensor | None = None               # per-image count loss [B]

    def attention_request(self) -> AttentionRequest | None:
        if self.mic_mode == "off":
            return None
        return AttentionRequest(self_layers=[self.self_layer], cross_layers=self.cross_layers)

    # ------------------------------------------------------------------ the two counts
    def _mic_terms(self, out, batch) -> tuple[torch.Tensor, dict, dict]:
        gen = self.generator
        with nullcontext() if self.mic_mode == "loss" else torch.no_grad():
            tok = [[idx[-1]] for idx in gen.token_indices(batch.prompts, batch.object_words)]  # MIC: last sub-token
            a = object_attention_map(out.cross_attn, self.cross_layers, tok, gen.layer_grids(), self.grid,
                                     smoothing_sigma=0.0, normalize=False).flatten(1)
            fg = a > otsu_threshold(a)[:, None]
            W = masked_symmetric_attention(out.self_attn[self.self_layer], fg)
            hard = mic_hard_count(W, self.grid, self.params)
            soft = mic_soft_count(W, fg, hard["eps"].to(W.dtype), self.params)
            k_hat, n = soft["k_hat"], batch.counts
            v = (fg.sum(-1) >= self.min_foreground).to(k_hat.dtype)
            per = count_loss(k_hat, n, self.eps_k, self.huber_eta)
            l_cnt = ((per * v).sum() / v.sum().clamp_min(1.0)).float()
        with torch.no_grad():
            nd, kh = n.double(), hard["count"].double()
            logs = {"M/k_soft": k_hat.mean().item(), "M/k_hard": kh.mean().item(),
                    "M/err_soft": (k_hat - nd).abs().mean().item(), "M/err_hard": (kh - nd).abs().mean().item(),
                    "M/exact_hard": (kh == nd).double().mean().item(),
                    "M/soft_minus_hard": (k_hat - kh).mean().item(), "M/eps": hard["eps"].double().mean().item(),
                    "M/n_fg": fg.sum(-1).double().mean().item(), "M/n_core": soft["n_core"].mean().item(),
                    "M/valid_frac": v.mean().item()}
        vis = {"labels": hard["labels"].cpu(), "fg": fg.cpu(), "grid": self.grid,
               "k_hard": hard["count"].cpu(), "k_soft": k_hat.detach().cpu()}
        return l_cnt, logs, vis

    def owl_nouns(self, batch) -> list[str]:
        return list(batch.shapes) if self.owl_noun == "object" else [self.owl_noun] * len(batch.shapes)

    def _owl_terms(self, out, batch) -> tuple[dict[str, torch.Tensor], dict, dict]:
        """All OWLv2-based terms from one detector pass:
          det   rank hinge (run 1)               ocnt  Huber_κ(log((k̂+c)/(n+c)))
          bnd   boundary hinge on u_n, u_{n+1}   pair  ordering of k̂ across counts of the same noise
          rank  balanced rank hinge (run 3): missing and extra boxes pushed equally, no 1/n bias"""
        img = self.generator.decode(out.x0_hat, grad=True)                          # [-1, 1], with gradient
        r = self.owl.count_loss(img, self.owl_nouns(batch), batch.counts)
        k_soft = r["soft_grad"]
        terms = {"det": r["loss"].mean(), "bnd": r["bnd"].mean(),
                 "ocnt": log_ratio_count_loss(k_soft, batch.counts, self.cnt_c, self.cnt_kappa).mean()}
        rank_each = torch.stack([balanced_rank_hinge(u, int(n), self.owl.p.margin)
                                 for u, n in zip(r["margins"], batch.counts.tolist())])
        terms["rank"] = rank_each.mean()
        terms["pair"], pairs = pairwise_order_loss(k_soft, batch.counts, batch.eps_index, self.pair_gamma, self.cnt_c)
        with torch.no_grad():
            ocnt_each = log_ratio_count_loss(k_soft, batch.counts, self.cnt_c, self.cnt_kappa)
            # per-image count loss for train.per_image_grad = loss (weighted like the stage terms)
            self.last_image_loss = (float(self.weights.get("rank", 0.0)) * rank_each.detach()
                                    + float(self.weights.get("ocnt", 0.0)) * ocnt_each.detach())
            # one record per training image (written to per_image.jsonl by the trainer): loss by n, by object
            self.last_items = [
                {"object": o, "n": int(n), "eps": int(e), "k_hard": int(k), "k_soft": round(float(ks), 3),
                 "rank": round(float(rl), 4), "ocnt": round(float(ol), 4),
                 "u_n": round(float(u[n - 1]), 3) if 0 < n <= u.numel() else None,
                 "u_n1": round(float(u[n]), 3) if n < u.numel() else None}
                for o, n, e, k, ks, rl, ol, u in zip(self.owl_nouns(batch), batch.counts.tolist(),
                                                    batch.eps_index.tolist(), r["hard"].tolist(), k_soft.tolist(),
                                                    rank_each.tolist(), ocnt_each.tolist(),
                                                    [m.detach() for m in r["margins"]])]
            nd, kh = batch.counts.double(), r["hard"].double()
            logs = {"OWL/k_hard": kh.mean().item(), "OWL/k_soft": r["soft"].double().mean().item(),
                    "OWL/err_hard": (kh - nd).abs().mean().item(),
                    "OWL/exact": (kh == nd).double().mean().item()}
            if pairs is not None:   # share of pairs where the larger n got more objects (≤ 0.5 if n is ignored)
                logs["OWL/pair_acc"] = (kh[pairs[1]] > kh[pairs[0]]).double().mean().item()
                logs["OWL/pair_tie"] = (kh[pairs[1]] == kh[pairs[0]]).double().mean().item()
        return terms, logs, {"boxes": r["boxes"], "owl_hard": r["hard"].cpu()}

    def method_terms(self, out, batch, step):
        terms, logs, vis = {}, {}, {}
        if self.mic_mode != "off":
            terms["cnt"], lg, v = self._mic_terms(out, batch)
            logs.update(lg)
            vis.update(v)
        else:
            terms["cnt"] = torch.zeros((), device=out.x0_hat.device)
        if self.owl is not None:
            owl_terms, lg, v = self._owl_terms(out, batch)
            terms.update(owl_terms)
            logs.update(lg)
            vis.update(v)
            if "M/k_hard" in logs:   # do the two counts agree? (MIC is never trained on here unless mode=loss)
                logs["MIC_minus_OWL"] = logs["M/k_hard"] - logs["OWL/k_hard"]
        else:
            for t in self.OWL_TERMS:
                terms[t] = torch.zeros((), device=out.x0_hat.device)
        self.last_vis = vis or None
        return terms, logs

    def _soft_cos(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Cosine that fades to 0 for edits much smaller than cos_floor (in d_low units)."""
        c = self.cos_floor * a.shape[-1] ** 0.5
        return (a * b).sum(-1) / ((a.norm(dim=-1) + c) * (b.norm(dim=-1) + c))

    def shortcut_terms(self, z_geom, eps, counts_geom) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
        d = low_band(z_geom - eps[:, None], self.pool).flatten(2)                  # [Be, J, D] coarse edits
        Be, J, D = d.shape
        zero = 0.0 * d.sum()
        logs: dict[str, float] = {"shortcut/edit_size": float(d.detach().norm(dim=-1).mean() / D ** 0.5)}
        ndiff = zero
        if J >= 2:
            ia, ib = torch.triu_indices(J, J, 1)
            cs = self._soft_cos(d[:, ia], d[:, ib])                               # [Be, pairs]
            ndiff = ndiff + (F.relu(cs - self.ndiff_margin) ** 2).mean()
            with torch.no_grad():
                raw = F.cosine_similarity(d[:, ia], d[:, ib], dim=-1)
            logs["shortcut/ndiff_cos"] = float(raw.mean())                       # 1.0 = same edit for every n
        shared = zero
        if counts_geom is not None:
            flat_d, flat_n = d.reshape(Be * J, D), counts_geom.reshape(-1).tolist()
            cos_list, raw_list = [], []
            for k, n in enumerate(flat_n):
                mu = self._edit_mean.get(int(n))
                if mu is not None and mu.shape[-1] == D:
                    mu = mu.to(flat_d.device, flat_d.dtype)
                    cos_list.append(self._soft_cos(flat_d[k], mu) ** 2)
                    raw_list.append(float(F.cosine_similarity(flat_d[k].detach(), mu, dim=0)))
            if cos_list:
                shared = shared + torch.stack(cos_list).mean()
                logs["shortcut/shared_cos"] = sum(raw_list) / len(raw_list)        # 1.0 = one edit for every noise
            with torch.no_grad():                                                 # update running means
                for k, n in enumerate(flat_n):
                    v = flat_d[k].detach().float().cpu()
                    mu = self._edit_mean.get(int(n))
                    self._edit_mean[int(n)] = v if mu is None or mu.shape[-1] != D else                         self.shared_momentum * mu + (1 - self.shared_momentum) * v
        return {"ndiff": ndiff, "shared": shared}, logs

    def extra_shared_terms(self, z_geom, eps, counts_geom=None):
        white, white_logs = whiteness_loss(z_geom, self.pool, self.white_lags, self.white_q)
        terms = {"anc_low": band_anchor_loss(z_geom, eps, self.pool, self.band_delta), "white": white}
        sc_terms, sc_logs = self.shortcut_terms(z_geom, eps, counts_geom)
        terms.update(sc_terms)
        with torch.no_grad():
            d = band_distance(z_geom, eps, self.pool)
            logs = {"geom/d_low_mean": d.mean().item(), "geom/d_low_max": d.max().item(),
                    **band_whiteness(z_geom, self.pool), **white_logs, **sc_logs}
        return terms, logs

    # ------------------------------------------------------------------ previews
    @torch.no_grad()
    def count_images(self, images: torch.Tensor, nouns: list[str]) -> list[int] | None:
        """OWLv2 hard counts of decoded images (for preview logs). None if OWLv2 is off."""
        if self.owl is None:
            return None
        r = self.owl.count_loss(images, nouns, torch.zeros(len(nouns), dtype=torch.long))
        return [int(v) for v in r["hard"]]
