"""Which stage of the chain makes the gradient rough: SDXL-Turbo (UNet), the VAE, or OWLv2?

grad_source.py: even sum_boxes sigmoid(z), OWLv2's raw response with no selection or target, has gradients over the
coarse noise that keep no direction under small moves. This script measures gradient stability (cos between the
gradient at the sampler's output and after a jitter of the coarse noise, as in grad_roughness.py) for signals that
stop at different points of  coarse noise -> SDXL-Turbo -> latent x0 -> VAE -> image -> OWLv2:

  lat_proj   w . x0_latent, w a fixed random direction            UNet only
  img_mean   mean image brightness                                 UNet + VAE
  img_red    mean redness R - (G + B) / 2                          UNet + VAE
  img_proj   v . avgpool8(image) (64x64), v a fixed random direction  UNet + VAE
  score_sum  sum over boxes of sigmoid(z) (OWLv2), wrt the noise   the whole chain
  owl_img    d score_sum / d image (pixels), compared between the base image and the jittered image
                                                                   OWLv2 alone, at the image change the jitter causes
Also reports how much the jitter changes the latent and the image (relative L2), so the moves are comparable.

    python scripts/grad_stage.py --ckpt runs/m_overfit_8seeds_apple_seed1_sdxl/sampler_step000300.pt \\
        --out runs/grad_stage_unstable_s1_300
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
from countsampler.novel.losses.owl_count import OwlCountCritic
from countsampler.training import load_sampler_checkpoint
from countsampler.utils.config import wrap
from countsampler.utils.misc import resolve_device

NOISE_SIGNALS = ("lat_proj", "img_mean", "img_red", "img_proj", "score_sum")
ALL_SIGNALS = NOISE_SIGNALS + ("owl_img",)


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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sampler, ckpt = load_sampler_checkpoint(args.ckpt)
    cfg = wrap(ckpt["config"])
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    if hasattr(gen.vae, "enable_gradient_checkpointing"):
        gen.vae.enable_gradient_checkpointing()
    owl = OwlCountCritic(device=device, gradient_checkpointing=True)
    sampler = sampler.to(device).eval()
    k = int(cfg.sampler.get("pool", 4))
    prompter = build_prompt_sampler(cfg.data)
    timesteps = list(cfg.generator.get("timesteps", [999]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(1234)
    fixed = torch.Generator().manual_seed(99)
    w_lat = torch.randn(1, *gen.latent_shape, generator=fixed).to(device)
    v_img = None                                               # set at the first image (its size is known then)

    def signals_at(z0, enc, xi):
        nonlocal v_img
        delta = xi.clone().requires_grad_(True)
        z = z0 + F.interpolate(delta, scale_factor=k, mode="nearest") / k
        x0 = gen.unroll(z, enc, timesteps)[-1].x0_hat
        img = gen.decode(x0, grad=True)
        small = F.avg_pool2d(img, 8)
        if v_img is None:
            v_img = torch.randn(small.shape, generator=fixed).to(device)
        logits, _ = owl.detect(img, [args.object])
        val = {"lat_proj": (w_lat.to(x0.dtype) * x0).sum().float() / w_lat.numel() ** 0.5,
               "img_mean": img.mean(),
               "img_red": (img[:, 0] - 0.5 * (img[:, 1] + img[:, 2])).mean(),
               "img_proj": (v_img * small).sum() / v_img.numel() ** 0.5,
               "score_sum": torch.sigmoid(logits[0]).sum()}
        res = {}
        for name in NOISE_SIGNALS:
            g = torch.autograd.grad(val[name], delta, retain_graph=True)[0]
            res[name] = g.flatten().float().cpu()
        res["owl_img"] = torch.autograd.grad(val["score_sum"], img)[0].flatten().float().cpu()
        return res, x0.detach().float(), img.detach().float()

    recs = []
    for seed in args.seeds:
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        for n in args.counts:
            enc = gen.encode_prompts([prompter.prompt(n, "", args.object)[0]])
            with torch.no_grad():
                z0 = sampler(eps, torch.tensor([n], device=device), enc.pooled.float())
            shape = (1, z0.shape[1], z0.shape[2] // k, z0.shape[3] // k)
            g0, x00, img0 = signals_at(z0, enc, torch.zeros(shape, device=device))
            rec = {"seed": seed, "n": n, "stab": {}, "moved": {}}
            for sg in args.sigmas:
                acc = {s: [] for s in ALL_SIGNALS}
                dl, di = [], []
                for _ in range(args.draws):
                    xi = (torch.randn(shape, generator=rng) * sg).to(device)
                    gj, x0j, imgj = signals_at(z0, enc, xi)
                    for s in ALL_SIGNALS:
                        acc[s].append(cos(g0[s], gj[s]))
                    dl.append(float((x0j - x00).norm() / x00.norm()))
                    di.append(float((imgj - img0).norm() / img0.norm()))
                rec["stab"][str(sg)] = {s: round(sum(v) / len(v), 4) for s, v in acc.items()}
                rec["moved"][str(sg)] = {"latent": round(sum(dl) / len(dl), 4), "image": round(sum(di) / len(di), 4)}
            recs.append(rec)
            print(f"seed {seed} n={n:2d}  " + "  |  ".join(
                f"σ={sg} (latent moved {rec['moved'][str(sg)]['latent']:.3f}, image {rec['moved'][str(sg)]['image']:.3f}): "
                + " ".join(f"{s} {v:+.2f}" for s, v in rec["stab"][str(sg)].items()) for sg in args.sigmas), flush=True)
            torch.cuda.empty_cache()

    lines = [f"checkpoint {args.ckpt}",
             "stability = mean cos(gradient at the sampler's output, gradient after a jitter of the coarse noise)",
             "1 = smooth, 0 = unrelated, <0 = reversed. owl_img: gradient wrt the image pixels, base image vs jittered image", ""]
    for sg in args.sigmas:
        ml = sum(r["moved"][str(sg)]["latent"] for r in recs) / len(recs)
        mi = sum(r["moved"][str(sg)]["image"] for r in recs) / len(recs)
        lines.append(f"σ = {sg}: the jitter moves the latent by {ml:.3f} and the image by {mi:.3f} (relative L2)")
    lines += ["", f"   {'signal':10s} {'stage':22s} " + "  ".join(f"σ={sg}".rjust(8) for sg in args.sigmas)]
    stage = {"lat_proj": "UNet", "img_mean": "UNet + VAE", "img_red": "UNet + VAE", "img_proj": "UNet + VAE",
             "score_sum": "whole chain", "owl_img": "OWLv2 alone (pixels)"}
    for s in ALL_SIGNALS:
        lines.append(f"   {s:10s} {stage[s]:22s} " + "  ".join(
            f"{sum(r['stab'][str(sg)][s] for r in recs) / len(recs):+8.3f}" for sg in args.sigmas))
    report = "\n".join(lines)
    print("\n" + report)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
