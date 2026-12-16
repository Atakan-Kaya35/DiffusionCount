"""Reachability study: can the coarse (16×16) noise of ONE seed be edited to give exactly n objects?

No sampler network: for each (object, seed, n, loss) we optimise the low-band edit δ directly (D2D-style,
per image) and record whether / when OWLv2's hard count hits n, and how far the noise had to move.

    z = ε + Up_k(MM(η + δ) − η)/k        η = k·AvgPool_k(ε), MM = per-channel moment matching
    step: g = ∇_δ L_count / ‖∇_δ L_count‖  +  λ_anc ∇_δ ReLU(d_low − δ_max)²   →  Adam on δ

Losses compared (countsampler/novel/losses/owl_count.py):
    rank_bal  balanced rank hinge           gap  largest-drop softmax + boundary hinge

    python scripts/reachability.py --config configs/method_m.yaml --config configs/method_m_sdxl.yaml \\
        --objects apple banana bicycle dog --seeds 0 1 --counts 1 2 3 5 7 10 --out runs/reach_sdxl
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from _common import base_parser, config_from_args

from countsampler.data.prompts import build_prompt_sampler
from countsampler.generator import FrozenTurboGenerator
from countsampler.generator.turbo import PromptEncoding
from countsampler.novel.losses.owl_count import (OwlCountCritic, OwlParams, balanced_rank_hinge,
                                                 gap_count_loss)
from countsampler.novel.lowband import moment_match, split_bands
from countsampler.utils.misc import resolve_device, save_image_grid

LOSSES = ("rank_bal", "gap")


def edit_noise(eps: torch.Tensor, low: torch.Tensor, delta: torch.Tensor, k: int,
               mm: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns z and d_low = ‖η′ − η‖/√D (same edit as the low-band sampler; mm = moment matching)."""
    new = moment_match(low + delta, low) if mm else low + delta
    z = eps + F.interpolate(new - low, scale_factor=k, mode="nearest") / k
    d = (new - low).flatten().norm() / (new.numel() ** 0.5)
    return z, d


@torch.no_grad()
def es_push(gen, owl, eps, low, delta, enc, obj, n, k, mm, args, rng):
    """Reward-based push from forward passes only: score the current edit and P antithetic trial pairs
    delta ± sigma·e (e ~ N(0, I) per coarse cell), then  g = Σ_p (L(+) − L(−)) e_p / (2·sigma·P)  — an
    evolution-strategies estimate of ∂L/∂delta for the Gaussian-smoothed loss. Returns (g, L(delta), count, d_low)."""
    s, P = args.es_sigma, args.es_pairs
    e = torch.randn((P, *low.shape[1:]), generator=rng).to(low.device, low.dtype)
    base = delta.detach()
    trials = torch.cat([base, base + s * e, base - s * e])                    # [1 + 2P, C, h, w]
    zs = [edit_noise(eps, low, t[None], k, mm) for t in trials]
    zb = torch.cat([z for z, _ in zs])
    B = zb.shape[0]
    encb = PromptEncoding(enc.hidden.expand(B, *enc.hidden.shape[1:]), enc.pooled.expand(B, *enc.pooled.shape[1:]),
                          None if enc.time_ids is None else enc.time_ids.expand(B, *enc.time_ids.shape[1:]))
    imgs = gen.decode(gen.generate_latents(zb, encb))
    r = owl.count_loss(imgs, [obj] * B, torch.full((B,), n))
    L = torch.stack([balanced_rank_hinge(u, n, owl.p.margin) for u in r["margins"]]).float()
    g = ((L[1:1 + P] - L[1 + P:]).view(P, 1, 1, 1) * e).sum(0, keepdim=True) / (2 * s * P)
    return g, L[0], int(r["hard"][0]), zs[0][1]


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--objects", nargs="+", default=["apple", "banana", "bicycle", "dog"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 2, 3, 5, 7, 10])
    ap.add_argument("--losses", nargs="+", default=list(LOSSES), choices=LOSSES)
    ap.add_argument("--steps", type=int, default=40, help="max optimisation steps per (object, seed, n, loss)")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--delta_max", type=float, default=0.5, help="allowed d_low before the anchor pushes back")
    ap.add_argument("--anc_weight", type=float, default=10.0, help="0 = no anchor (free edit)")
    ap.add_argument("--moment_match", type=int, default=1, help="0 = free edit: no per-channel moment matching")
    ap.add_argument("--estimator", choices=("backprop", "es"), default="backprop",
                    help="es = reward-based push from forward passes only (antithetic evolution-strategies estimate "
                         "of the rank_bal gradient over the coarse edit); backprop = autograd through the chain")
    ap.add_argument("--es_pairs", type=int, default=4, help="es: antithetic pairs (+eps, -eps) per step")
    ap.add_argument("--es_sigma", type=float, default=0.1, help="es: size of the trial edits (per coarse cell)")
    ap.add_argument("--hold", type=int, default=2, help="stop after the count equals n this many steps in a row")
    ap.add_argument("--gap_temp", type=float, default=0.25)
    ap.add_argument("--skip_exact", type=int, default=1, help="1 = do not optimise when the base image is already right")
    ap.add_argument("--out", default="runs/reach_sdxl")
    args = ap.parse_args()
    cfg = config_from_args(args)

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    if hasattr(gen.vae, "enable_gradient_checkpointing"):
        gen.vae.enable_gradient_checkpointing()
    oc = cfg.method.get("owl") or {}
    owl = OwlCountCritic(device=device, gradient_checkpointing=True,
                         params=OwlParams(**{k: oc[k] for k in OwlParams.__dataclass_fields__ if k in oc}))
    k = int(cfg.sampler.get("pool", 4))
    mm = bool(args.moment_match)
    prompter = build_prompt_sampler(cfg.data)                 # same prompt as training ("five apples" with {count})
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():                                     # resume: skip finished cells
        for line in res_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["object"], r["seed"], r["n"], r["loss"]))
    t_start = time.time()
    total = len(args.objects) * len(args.seeds) * len(args.counts) * len(args.losses)
    cell = 0
    for obj in args.objects:
        for seed in args.seeds:
            eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
            low, _ = split_bands(eps, k)
            for n in args.counts:
                prompt = prompter.prompt(n, "", obj)[0]
                enc = gen.encode_prompts([prompt])
                with torch.no_grad():
                    base_img = gen.decode(gen.generate_latents(eps, enc))
                    base_count = int(owl.count_loss(base_img, [obj], torch.zeros(1, dtype=torch.long))["hard"][0])
                save_image_grid(F.interpolate(base_img, scale_factor=0.5, mode="bilinear", antialias=True),
                                out / "images" / f"{obj}_s{seed}_n{n:02d}_base.png", nrow=1)
                for loss_name in args.losses:
                    cell += 1
                    if (obj, seed, n, loss_name) in done:
                        continue
                    if base_count == n and args.skip_exact:     # already right without any edit
                        rec = {"object": obj, "seed": seed, "n": n, "loss": loss_name, "prompt": prompt,
                               "base_count": base_count, "first_hit": 0, "final_count": n, "exact_final": True,
                               "best_err": 0, "d_low_final": 0.0, "steps_run": 0, "sec": 0.0,
                               "image": f"{obj}_s{seed}_n{n:02d}_base.png", "traj": []}
                        with res_path.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")
                        print(f"[{cell}/{total}] {obj} seed {seed} n={n} {loss_name}: base already {n}", flush=True)
                        continue
                    delta = torch.zeros_like(low, requires_grad=True)
                    opt = torch.optim.Adam([delta], lr=args.lr)
                    traj, hit, streak, t0 = [], None, 0, time.time()
                    img = base_img
                    es_rng = torch.Generator().manual_seed(1000 * seed + n)
                    for step in range(args.steps):
                        if args.estimator == "es":
                            g, loss, hard, d = es_push(gen, owl, eps, low, delta, enc, obj, n, k, mm, args, es_rng)
                            gap_k = None
                        else:
                            z, d = edit_noise(eps, low, delta, k, mm)
                            x0 = gen.unroll(z, enc)[-1].x0_hat
                            img = gen.decode(x0, grad=True)
                            r = owl.count_loss(img, [obj], torch.tensor([n]))
                            u = r["margins"][0]
                            if loss_name == "rank_bal":
                                loss, gap_k = balanced_rank_hinge(u, n, owl.p.margin), None
                            else:
                                loss, gap_k = gap_count_loss(u, n, args.gap_temp, owl.p.margin)
                            hard = int(r["hard"][0])
                        traj.append({"step": step, "count": hard, "gap_count": gap_k, "loss": float(loss),
                                     "d_low": float(d)})
                        streak = streak + 1 if hard == n else 0
                        if hard == n and hit is None:
                            hit = step
                        if streak >= args.hold:
                            break
                        if args.estimator != "es":
                            g = torch.autograd.grad(loss, delta)[0]
                            del x0, img, r, u, z
                        g = g / g.norm().clamp_min(1e-12)                  # unit-length count step
                        _, d2 = edit_noise(eps, low, delta, k, mm)
                        anc = args.anc_weight * F.relu(d2 - args.delta_max) ** 2
                        if args.anc_weight > 0 and anc.requires_grad and float(anc) > 0:
                            g = g + torch.autograd.grad(anc, delta)[0]
                        opt.zero_grad(set_to_none=True)
                        delta.grad = g
                        opt.step()
                        del loss
                        img = None
                    with torch.no_grad():                              # final image (also when it stopped on a hit)
                        z, d = edit_noise(eps, low, delta, k, mm)
                        img = gen.decode(gen.generate_latents(z, enc))
                        final = int(owl.count_loss(img, [obj], torch.zeros(1, dtype=torch.long))["hard"][0])
                    name = f"{obj}_s{seed}_n{n:02d}_{loss_name}.png"
                    save_image_grid(F.interpolate(img, scale_factor=0.5, mode="bilinear", antialias=True),
                                    out / "images" / name, nrow=1)
                    rec = {"object": obj, "seed": seed, "n": n, "loss": loss_name, "prompt": prompt,
                           "base_count": base_count,
                           "first_hit": hit, "final_count": final, "exact_final": final == n,
                           "best_err": min(abs(t["count"] - n) for t in traj), "d_low_final": float(d),
                           "steps_run": len(traj), "sec": round(time.time() - t0, 1), "image": name,
                           "estimator": args.estimator,
                           "evals": len(traj) * (1 + 2 * args.es_pairs if args.estimator == "es" else 1),
                           "traj": traj}
                    with res_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    el = time.time() - t_start
                    print(f"[{cell}/{total}] {obj} seed {seed} n={n} {loss_name}: base {base_count} -> "
                          f"final {final} (hit at {hit}) d_low {float(d):.2f}  {rec['sec']}s  elapsed {el/60:.1f} min",
                          flush=True)
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
