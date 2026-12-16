"""How rough is the count-loss landscape over the coarse noise?

grad_conflict.py found that the per-case gradients are nearly orthogonal, even across seeds at the same n. Two causes
look the same there: (1) every noise truly needs its own edit, or (2) the landscape is so rough that a gradient taken
at one point is mostly local noise, hiding a shared direction. This script separates them.

For each case (seed, n) at the sampler's output z (checkpoint given), with the coarse edit δ (z = z0 + Up_k(δ)/k,
k = pool, so only the 16x16 band moves, like the sampler):
  g(δ) = ∂L/∂δ of the balanced rank hinge on OWLv2 (through SDXL-Turbo and the VAE), at δ = 0
  repeat      g(0) again (determinism check; should be 1.00)
  jitter σ    g(ξ) for ξ ~ N(0, σ²) per coarse cell (d_low(ξ) ≈ σ), several draws per σ
Reports:
  1. stability   mean cos(g(0), g(ξ)) per σ   (≈ 1 smooth; ≈ 0 rough)
  2. counts      how often OWLv2's count changes under the jitter
  3. hidden common direction: cross-seed cosine at the same n, raw g(0) vs the smoothed gradient
                 ḡ = mean over {0} ∪ jitters at --smooth_sigma (if roughness hides a shared edit, ḡ agrees more)
Reference: two random directions in this space (4x16x16 = 1024 dims) have |cos| ≈ 0.03.

    python scripts/grad_roughness.py --ckpt runs/m_overfit_8seeds_apple_seed1_sdxl/sampler_step000300.pt \\
        --counts 3 9 --out runs/grad_rough_unstable_s1_300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.data.prompts import build_prompt_sampler
from countsampler.generator import FrozenTurboGenerator
from countsampler.novel.losses.owl_count import (OwlCountCritic, OwlParams, ViewParams, apply_view,
                                                 balanced_rank_hinge, draw_views)
from countsampler.training import load_sampler_checkpoint
from countsampler.utils.config import wrap
from countsampler.utils.misc import resolve_device


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-12))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--object", default="apple")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--counts", type=int, nargs="+", default=[3, 9])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.02, 0.05, 0.1])
    ap.add_argument("--draws", type=int, default=3, help="jitter draws per sigma")
    ap.add_argument("--smooth_sigma", type=float, default=0.05)
    ap.add_argument("--eot", type=int, default=0,
                    help="average the loss over this many random views of the image (0 = off, the plain loss). "
                         "Within a case, g(0) and every jittered g(ξ) use the SAME views (common random numbers), so "
                         "the stability measures the smoothed landscape; 'repeat' uses fresh views and so measures "
                         "the sampling noise of a finite number of views")
    ap.add_argument("--zoom_max", type=float, default=ViewParams.zoom_max)
    ap.add_argument("--blur_max", type=float, default=ViewParams.blur_max)
    ap.add_argument("--noise_std", type=float, default=ViewParams.noise_std)
    ap.add_argument("--no_flip", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    vp = ViewParams(zoom_max=args.zoom_max, flip=not args.no_flip, blur_max=args.blur_max, noise_std=args.noise_std)
    view_rng = torch.Generator().manual_seed(4321)   # separate from `rng`, so the jitters match the eot=0 run

    sampler, ckpt = load_sampler_checkpoint(args.ckpt)
    cfg = wrap(ckpt["config"])
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    if hasattr(gen.vae, "enable_gradient_checkpointing"):
        gen.vae.enable_gradient_checkpointing()
    oc = cfg.method.get("owl") or {}
    owl = OwlCountCritic(device=device, gradient_checkpointing=True,
                         params=OwlParams(**{k: oc[k] for k in OwlParams.__dataclass_fields__ if k in oc}))
    sampler = sampler.to(device).eval()
    k = int(cfg.sampler.get("pool", 4))
    prompter = build_prompt_sampler(cfg.data)
    timesteps = list(cfg.generator.get("timesteps", [999]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1234)

    def grad_at(z0, enc, n, xi, views=None):
        delta = xi.clone().requires_grad_(True)
        z = z0 + F.interpolate(delta, scale_factor=k, mode="nearest") / k
        img = gen.decode(gen.unroll(z, enc, timesteps)[-1].x0_hat, grad=True)
        if not views:
            r = owl.count_loss(img, [args.object], torch.tensor([n]))
            loss = balanced_rank_hinge(r["margins"][0], n, owl.p.margin)
            g = torch.autograd.grad(loss, delta)[0] if loss.requires_grad and float(loss) > 0 else torch.zeros_like(delta)
            return g.flatten().float().cpu(), int(r["hard"][0]), float(loss)
        # EOT: mean loss over the views. OWLv2 runs once per view on a detached copy of the image (one view in memory
        # at a time); the summed image gradient then goes back through the VAE and SDXL-Turbo once.
        img_d = img.detach().requires_grad_(True)
        total, view_counts = 0.0, []
        for v in views:
            r = owl.count_loss(apply_view(img_d, v), [args.object], torch.tensor([n]))
            view_counts.append(int(r["hard"][0]))
            loss = balanced_rank_hinge(r["margins"][0], n, owl.p.margin) / len(views)
            if loss.requires_grad and float(loss) > 0:
                loss.backward()
            total += float(loss)
        with torch.no_grad():
            count = int(owl.count_loss(img_d.detach(), [args.object], torch.tensor([n]))["hard"][0])
        grad_at.last_views = (count, view_counts)
        if img_d.grad is None or float(img_d.grad.norm()) == 0:
            return torch.zeros_like(delta).flatten().float().cpu(), count, total
        g = torch.autograd.grad(img, delta, grad_outputs=img_d.grad)[0]
        return g.flatten().float().cpu(), count, total

    recs, base, smooth = [], {}, {}
    for seed in args.seeds:
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        for n in args.counts:
            enc = gen.encode_prompts([prompter.prompt(n, "", args.object)[0]])
            with torch.no_grad():
                z0 = sampler(eps, torch.tensor([n], device=device), enc.pooled.float())
            shape = (1, z0.shape[1], z0.shape[2] // k, z0.shape[3] // k)
            views = draw_views(args.eot, vp, view_rng) if args.eot > 0 else None          # fixed for this case
            fresh = draw_views(args.eot, vp, view_rng) if args.eot > 0 else None          # for the repeat only
            g0, c0, l0 = grad_at(z0, enc, n, torch.zeros(shape, device=device), views)
            vc = getattr(grad_at, "last_views", None) if views else None
            g_rep, _, _ = grad_at(z0, enc, n, torch.zeros(shape, device=device), fresh)
            rec = {"seed": seed, "n": n, "count": c0, "loss": round(l0, 4), "zero_grad": bool(g0.norm() == 0),
                   "repeat_cos": round(cos(g0, g_rep), 4), "jitter": {}}
            if vc:
                rec["view_counts"] = vc[1]
            sm = [g0]
            for s in args.sigmas:
                cs, changed = [], 0
                for _ in range(args.draws):
                    xi = (torch.randn(shape, generator=rng) * s).to(device)
                    g, c, _ = grad_at(z0, enc, n, xi, views)
                    cs.append(cos(g0, g))
                    changed += int(c != c0)
                    if s == args.smooth_sigma:
                        sm.append(g)
                rec["jitter"][str(s)] = {"cos": round(sum(cs) / len(cs), 4), "count_changed": changed}
            base[(seed, n)], smooth[(seed, n)] = g0, torch.stack(sm).mean(0)
            recs.append(rec)
            print(f"seed {seed} n={n:2d} OWLv2 {c0:2d} loss {l0:.3f} repeat {rec['repeat_cos']:.3f}  "
                  + "  ".join(f"σ={s}: cos {v['cos']:+.3f} (count changed {v['count_changed']}/{args.draws})"
                              for s, v in rec["jitter"].items()), flush=True)
            torch.cuda.empty_cache()

    live = [r for r in recs if not r["zero_grad"]]
    lines = [f"checkpoint {args.ckpt}", f"{len(live)} of {len(recs)} cases have a non-zero gradient", ""]
    if args.eot:
        vv = [(r["count"], c) for r in recs for c in r.get("view_counts", [])]
        lines += [f"EOT: {args.eot} views/gradient ({vp}); a view's OWLv2 count equals the plain image's in "
                  f"{sum(a == b for a, b in vv)}/{len(vv)} views, mean |difference| "
                  f"{sum(abs(a - b) for a, b in vv) / max(1, len(vv)):.2f}", ""]
    lines += [
             f"0. determinism: mean cos(g, g repeated) = {sum(r['repeat_cos'] for r in live) / max(1, len(live)):.3f}",
             "", "1. stability of a case's gradient under a small move of the coarse noise (1 = smooth, 0 = rough)"]
    for s in args.sigmas:
        for n in args.counts:
            rs = [r for r in live if r["n"] == n]
            if rs:
                lines.append(f"   σ = {s:<5}  n = {n:2d}: mean cos {sum(r['jitter'][str(s)]['cos'] for r in rs) / len(rs):+.3f}   "
                             f"count changed in {sum(r['jitter'][str(s)]['count_changed'] for r in rs)}/{len(rs) * args.draws} draws")
    lines += ["", f"2. hidden common direction? cross-seed cosine at the same n (random ≈ ±0.03), raw vs smoothed "
                  f"(mean of g(0) and {args.draws} jitters at σ = {args.smooth_sigma})"]
    for n in args.counts:
        keys = [(r["seed"], n) for r in live if r["n"] == n]
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        if pairs:
            raw = sum(cos(base[a], base[b]) for a, b in pairs) / len(pairs)
            sm = sum(cos(smooth[a], smooth[b]) for a, b in pairs) / len(pairs)
            mean_dir = torch.stack([smooth[a] / smooth[a].norm().clamp_min(1e-12) for a in keys]).mean(0)
            lines.append(f"   n = {n:2d}: raw {raw:+.3f}   smoothed {sm:+.3f}   ({len(pairs)} pairs; "
                         f"length of the mean unit direction {float(mean_dir.norm()):.3f}, random ≈ {1 / len(keys) ** 0.5:.3f})")
    if len(args.counts) >= 2:
        a_n, b_n = args.counts[0], args.counts[-1]
        same = [cos(smooth[(s, a_n)], smooth[(s, b_n)]) for s in args.seeds
                if (s, a_n) in smooth and (s, b_n) in smooth and smooth[(s, a_n)].norm() > 0 and smooth[(s, b_n)].norm() > 0]
        if same:
            lines.append(f"   same seed, n = {a_n} vs n = {b_n} (smoothed): mean cos {sum(same) / len(same):+.3f}")
    report = "\n".join(lines)
    print("\n" + report)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
