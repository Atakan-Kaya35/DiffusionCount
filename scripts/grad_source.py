"""Where does the roughness of the count-loss gradient come from?

grad_roughness.py: the gradient of the training loss over the coarse noise keeps no direction under moves of 10 % of
a typical edit. This script measures the same stability for four signals computed from ONE generator + OWLv2 pass,
ordered from the training loss down to the raw detector response:

  rank_bal   balanced rank hinge on the SELECTED instances (the training loss)       selection + hinge
  soft_sel   (log(k_sel + c) - log(n + c))^2, k_sel = sum_sel sigmoid(u / T)           selection, no hinge
  soft_all   (log(k_all + c) - log(n + c))^2, k_all = sum over ALL boxes (area >= min_area) of sigmoid(u / T)
                                                                                     no selection, no hinge
  score_sum  sum over all boxes of sigmoid(z)  (no target at all)                      detector + generator only

The first signal whose gradient is stable says which stage makes the landscape rough. Stability = mean cos between
the gradient at the sampler's output and at jittered points (coarse noise moved by sigma, in d_low units).

    python scripts/grad_source.py --ckpt runs/m_overfit_8seeds_apple_seed1_sdxl/sampler_step000300.pt \\
        --out runs/grad_source_unstable_s1_300
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.data.prompts import build_prompt_sampler
from countsampler.generator import FrozenTurboGenerator
from countsampler.novel.losses.owl_count import OwlCountCritic, OwlParams, balanced_rank_hinge, select_instances
from countsampler.training import load_sampler_checkpoint
from countsampler.utils.config import wrap
from countsampler.utils.misc import resolve_device

SIGNALS = ("rank_bal", "soft_sel", "soft_all", "score_sum")


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--object", default="apple")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--counts", type=int, nargs="+", default=[3, 9])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.02, 0.05])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--c", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sampler, ckpt = load_sampler_checkpoint(args.ckpt)
    cfg = wrap(ckpt["config"])
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    if hasattr(gen.vae, "enable_gradient_checkpointing"):
        gen.vae.enable_gradient_checkpointing()
    oc = cfg.method.get("owl") or {}
    owl = OwlCountCritic(device=device, gradient_checkpointing=True,
                         params=OwlParams(**{k: oc[k] for k in OwlParams.__dataclass_fields__ if k in oc}))
    p = owl.p
    tau_z = math.log(p.threshold / (1 - p.threshold))
    sampler = sampler.to(device).eval()
    k = int(cfg.sampler.get("pool", 4))
    prompter = build_prompt_sampler(cfg.data)
    timesteps = list(cfg.generator.get("timesteps", [999]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1234)

    def grads_at(z0, enc, n, xi):
        delta = xi.clone().requires_grad_(True)
        z = z0 + F.interpolate(delta, scale_factor=k, mode="nearest") / k
        img = gen.decode(gen.unroll(z, enc, timesteps)[-1].x0_hat, grad=True)
        logits, boxes = owl.detect(img, [args.object])
        zl, bx = logits[0], boxes[0]
        scores = torch.sigmoid(zl.detach())
        keep = select_instances(scores, bx, p)                     # same selection as OwlCountCritic.count_loss
        if keep.numel() < n:
            keep = select_instances(scores, bx, p, cand_threshold=0.0)
        keep = keep[: max(p.max_rank, n + 1)]
        u = zl[keep] - tau_z
        area = (bx[:, 2:] - bx[:, :2]).clamp_min(0).prod(-1)
        u_all = zl[area >= p.min_area] - tau_z
        tgt = math.log(n + args.c)
        sig = {"rank_bal": balanced_rank_hinge(u, n, p.margin),
               "soft_sel": (torch.log(torch.sigmoid(u / p.temp).sum() + args.c) - tgt) ** 2,
               "soft_all": (torch.log(torch.sigmoid(u_all / p.temp).sum() + args.c) - tgt) ** 2,
               "score_sum": torch.sigmoid(zl).sum()}
        res = {}
        for j, (name, val) in enumerate(sig.items()):
            last = j == len(sig) - 1
            if val.requires_grad and float(val) > 0:
                g = torch.autograd.grad(val, delta, retain_graph=not last)[0]
            else:
                g = torch.zeros_like(delta)
            res[name] = (g.flatten().float().cpu(), float(val))
        return res, int((u.detach() > 0).sum())

    recs = []
    for seed in args.seeds:
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        for n in args.counts:
            enc = gen.encode_prompts([prompter.prompt(n, "", args.object)[0]])
            with torch.no_grad():
                z0 = sampler(eps, torch.tensor([n], device=device), enc.pooled.float())
            shape = (1, z0.shape[1], z0.shape[2] // k, z0.shape[3] // k)
            g0, c0 = grads_at(z0, enc, n, torch.zeros(shape, device=device))
            rec = {"seed": seed, "n": n, "count": c0, "values": {s: round(g0[s][1], 4) for s in SIGNALS},
                   "live": {s: bool(g0[s][0].norm() > 0) for s in SIGNALS}, "stab": {}}
            for sg in args.sigmas:
                acc = {s: [] for s in SIGNALS}
                for _ in range(args.draws):
                    xi = (torch.randn(shape, generator=rng) * sg).to(device)
                    gj, _ = grads_at(z0, enc, n, xi)
                    for s in SIGNALS:
                        if rec["live"][s] and gj[s][0].norm() > 0:
                            acc[s].append(cos(g0[s][0], gj[s][0]))
                rec["stab"][str(sg)] = {s: (round(sum(v) / len(v), 4) if v else None) for s, v in acc.items()}
            recs.append(rec)
            print(f"seed {seed} n={n:2d} OWLv2 {c0:2d}  " + "  ".join(
                f"σ={sg}: " + " ".join(f"{s} {v:+.2f}" if v is not None else f"{s}  -- "
                                        for s, v in rec["stab"][str(sg)].items()) for sg in args.sigmas), flush=True)
            torch.cuda.empty_cache()

    lines = [f"checkpoint {args.ckpt}",
             "stability = mean cos(gradient at the sampler's output, gradient after a jitter of the coarse noise)",
             "1 = smooth, 0 = unrelated, <0 = reversed; '-' = no case with a non-zero gradient", ""]
    header = f"   {'signal':10s} {'cases':>5s}  " + "  ".join(f"σ={sg} n={n:<2d}" for sg in args.sigmas for n in args.counts)
    lines.append(header)
    for s in SIGNALS:
        cells = []
        for sg in args.sigmas:
            for n in args.counts:
                v = [r["stab"][str(sg)][s] for r in recs if r["n"] == n and r["stab"][str(sg)][s] is not None]
                cells.append(f"{sum(v) / len(v):+.3f} ({len(v)})".rjust(12) if v else "   -".rjust(12))
        lines.append(f"   {s:10s} {sum(r['live'][s] for r in recs):5d}  " + "  ".join(cells))
    report = "\n".join(lines)
    print("\n" + report)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
