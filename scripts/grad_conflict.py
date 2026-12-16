"""Do the training cases pull the shared sampler weights in conflicting directions?

For one checkpoint and the overfit cases (seeds x counts), compute each case's gradient on the SAMPLER WEIGHTS of its
count loss (balanced rank hinge on OWLv2, through SDXL-Turbo and the VAE), with the per-image unit-length push at the
noise that training uses (train.per_image_grad: true):  g_i = J_i^T u_i,  u_i = dL_i/dz_i / ||dL_i/dz_i||.
The training step is (up to the optimiser) S = sum_i g_i. Reports:
  - mean cosine between case gradients, within and between count groups (low 1-4, mid 5-6, high 7-10)
  - same-noise conflict: cosine between the gradients of low-n and high-n cases of the SAME seed
  - leave-one-out alignment cos(g_i, S - g_i): does the rest of the batch help case i (> 0) or push against it (< 0)?
  - how much of the step each group carries: ||S_group|| and cos(S_group, S)
Only the count term is used (the pair term needs two counts of one noise; the noise-only terms do not touch the
generator).

    python scripts/grad_conflict.py --ckpt runs/m_overfit_8seeds_apple_seed1_sdxl/sampler_step000300.pt \\
        --out runs/grad_conflict_s1_300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.data.prompts import build_prompt_sampler
from countsampler.generator import FrozenTurboGenerator
from countsampler.novel.losses.owl_count import OwlCountCritic, OwlParams, balanced_rank_hinge
from countsampler.training import load_sampler_checkpoint
from countsampler.utils.config import wrap
from countsampler.utils.misc import resolve_device

GROUPS = {"low 1-4": range(1, 5), "mid 5-6": range(5, 7), "high 7-10": range(7, 11)}


def group_of(n: int) -> str:
    return next(g for g, r in GROUPS.items() if n in r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--object", default="apple")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--counts", type=int, nargs="+", default=list(range(1, 11)))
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
    sampler = sampler.to(device).train()
    params = [p for p in sampler.parameters() if p.requires_grad]
    prompter = build_prompt_sampler(cfg.data)
    timesteps = list(cfg.generator.get("timesteps", [999]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs, grads = [], []
    for seed in args.seeds:
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        for n in args.counts:
            enc = gen.encode_prompts([prompter.prompt(n, "", args.object)[0]])
            z = sampler(eps, torch.tensor([n], device=device), enc.pooled.float())
            img = gen.decode(gen.unroll(z, enc, timesteps)[-1].x0_hat, grad=True)
            r = owl.count_loss(img, [args.object], torch.tensor([n]))
            loss = balanced_rank_hinge(r["margins"][0], n, owl.p.margin)
            gz = torch.autograd.grad(loss, z, retain_graph=True)[0]
            zn = float(gz.norm())
            if zn > 0:
                gp = torch.autograd.grad(z, params, grad_outputs=gz / zn, allow_unused=True)
                g = torch.cat([(x if x is not None else torch.zeros_like(p)).flatten().float()
                               for x, p in zip(gp, params)]).cpu()
            else:
                g = torch.zeros(sum(p.numel() for p in params))
            grads.append(g)
            recs.append({"seed": seed, "n": n, "group": group_of(n), "owl": int(r["hard"][0]),
                         "exact": int(r["hard"][0]) == n, "loss": round(float(loss), 4), "zgrad": round(zn, 4),
                         "pgrad": round(float(g.norm()), 4)})
            print(f"seed {seed} n={n:2d}  OWLv2 {recs[-1]['owl']:2d}  loss {recs[-1]['loss']:.3f}  "
                  f"|g_z| {zn:.3f}  |g_param| {recs[-1]['pgrad']:.4f}", flush=True)
            del z, img, r, loss, gz
            torch.cuda.empty_cache()

    G = torch.stack(grads)                                     # [cases, params]
    norms = G.norm(dim=1)
    live = norms > 0
    U = torch.where(live[:, None], G / norms.clamp_min(1e-12)[:, None], torch.zeros_like(G))
    C = U @ U.T                                                # cosine matrix (0 for zero-gradient cases)
    S = G.sum(0)
    lines = [f"checkpoint {args.ckpt}", f"{int(live.sum())} of {len(recs)} cases have a non-zero gradient "
             f"(zero = already satisfied with margin)", ""]

    def mean_cos(ia, ib, same_seed=None):
        vals = [float(C[i, j]) for i in ia for j in ib if i != j and live[i] and live[j]
                and (same_seed is None or (recs[i]["seed"] == recs[j]["seed"]) == same_seed)]
        return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)

    idx = {g: [i for i, r in enumerate(recs) if r["group"] == g] for g in GROUPS}
    lines.append("1. mean cosine between case gradients (all seeds | same seed only)")
    names = list(GROUPS)
    for a in range(len(names)):
        for b in range(a, len(names)):
            m_all, k_all = mean_cos(idx[names[a]], idx[names[b]])
            m_same, k_same = mean_cos(idx[names[a]], idx[names[b]], same_seed=True)
            lines.append(f"   {names[a]:>9s} x {names[b]:<9s}  all {m_all:+.3f} ({k_all} pairs)   "
                         f"same seed {m_same:+.3f} ({k_same} pairs)")

    lines += ["", "2. leave-one-out alignment cos(g_i, S - g_i): does the rest of the step help case i?",
              "   group       cases  mean   share<0   mean|g_param|   (wrong cases only: mean, share<0)"]
    loo = []
    for i in range(len(recs)):
        rest = S - G[i]
        loo.append(float(G[i] @ rest / (norms[i] * rest.norm()).clamp_min(1e-12)) if live[i] else float("nan"))
        recs[i]["loo_align"] = round(loo[-1], 4) if live[i] else None
    for g in GROUPS:
        ii = [i for i in idx[g] if live[i]]
        ww = [i for i in ii if not recs[i]["exact"]]
        if not ii:
            continue
        mean_l = sum(loo[i] for i in ii) / len(ii)
        neg = sum(loo[i] < 0 for i in ii) / len(ii)
        pg = sum(float(norms[i]) for i in ii) / len(ii)
        w_txt = (f"{sum(loo[i] for i in ww) / len(ww):+.3f}, {sum(loo[i] < 0 for i in ww) / len(ww):.2f}"
                 if ww else "-")
        lines.append(f"   {g:>9s}   {len(ii):4d}  {mean_l:+.3f}   {neg:5.2f}     {pg:10.4f}        ({len(ww)} wrong: {w_txt})")

    lines += ["", "3. what each group contributes to the step S", f"   |S| = {float(S.norm()):.4f}"]
    for g in GROUPS:
        Sg = G[idx[g]].sum(0)
        lines.append(f"   {g:>9s}  |S_group| {float(Sg.norm()):.4f}   cos(S_group, S) "
                     f"{float(Sg @ S / (Sg.norm() * S.norm()).clamp_min(1e-12)):+.3f}")
    S_lo, S_hi = G[idx["low 1-4"]].sum(0), G[idx["high 7-10"]].sum(0)
    lines.append(f"   cos(S_low, S_high) = {float(S_lo @ S_hi / (S_lo.norm() * S_hi.norm()).clamp_min(1e-12)):+.3f}")

    report = "\n".join(lines)
    print("\n" + report)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    (out / "cases.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    torch.save({"cos": C, "records": recs}, out / "cosine.pt")


if __name__ == "__main__":
    main()
