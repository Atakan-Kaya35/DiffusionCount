"""Band reachability: which noise scales can move the count? Per-image optimisation, bands run FREE.

The base noise splits exactly into three independent bands (Haar pyramid, avg-pool + nearest up):
    ε = Up4(η16)/4 + Up2(d32)/2 + d64
    η16 = 4·AvgPool4(ε)              coarse, 4×16×16   (1/16 of the energy)
    d32 = m − Up2(η16)/2, m = 2·AvgPool2(ε)   middle detail, 4×32×32 (3/16)
    d64 = ε − Up2(m)/2               fine detail, 4×64×64 (12/16)
An arm edits a set of bands: z = ε + Σ_b Up(Δ_b). Each Δ_b is projected onto its own band (a 32/64 edit has
no coarser content), and NOTHING else is enforced: no anchor, no moment matching, no budget. How far each band
moved is only measured: d_b = ‖Δ_b‖ / ‖band_b‖ (1.0 = as large as the band itself).

Cases: by default the cases that per-seed coarse editing did NOT solve in an earlier reachability run.

    python scripts/reach_bands.py --config configs/method_m.yaml --config configs/method_m_sdxl.yaml \\
        --config configs/experiments/m_multi_owl_large.yaml --config configs/experiments/m_count_prompt.yaml \\
        --from_results runs/reach_count_prompt_sdxl/results.jsonl --arms 16 32 64 16,32,64 --out runs/reach_bands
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
from countsampler.novel.losses.owl_count import OwlCountCritic, OwlParams, balanced_rank_hinge
from countsampler.utils.misc import resolve_device, save_image_grid

BANDS = {"16": 4, "32": 2, "64": 1}           # band -> upsampling factor to 64×64


def split3(eps: torch.Tensor) -> dict[str, torch.Tensor]:
    low = F.avg_pool2d(eps, 4) * 4
    m = F.avg_pool2d(eps, 2) * 2
    return {"16": low, "32": m - F.interpolate(low, scale_factor=2, mode="nearest") / 2,
            "64": eps - F.interpolate(m, scale_factor=2, mode="nearest") / 2}


def project(delta: torch.Tensor, band: str) -> torch.Tensor:
    """Remove the part of a 32/64 edit that belongs to coarser bands (its 2×2 block means)."""
    if band == "16":
        return delta
    return delta - F.interpolate(F.avg_pool2d(delta, 2), scale_factor=2, mode="nearest")


def to_full(delta: torch.Tensor, band: str) -> torch.Tensor:
    f = BANDS[band]
    return delta if f == 1 else F.interpolate(delta, scale_factor=f, mode="nearest") / f


def main() -> None:
    ap = base_parser(__doc__)
    ap.add_argument("--from_results", default="runs/reach_count_prompt_sdxl/results.jsonl",
                    help="take the (object, seed, n) cases that were NOT solved there")
    ap.add_argument("--arms", nargs="+", default=["16", "32", "64", "16,32,64"])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--hold", type=int, default=2)
    ap.add_argument("--out", default="runs/reach_bands")
    args = ap.parse_args()
    cfg = config_from_args(args)

    cases = []
    for line in Path(args.from_results).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["final_count"] != r["n"] and (r["object"], r["seed"], r["n"]) not in cases:
            cases.append((r["object"], r["seed"], r["n"]))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    if hasattr(gen.vae, "enable_gradient_checkpointing"):
        gen.vae.enable_gradient_checkpointing()
    oc = cfg.method.get("owl") or {}
    owl = OwlCountCritic(device=device, gradient_checkpointing=True,
                         params=OwlParams(**{k: oc[k] for k in OwlParams.__dataclass_fields__ if k in oc}))
    prompter = build_prompt_sampler(cfg.data)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["object"], r["seed"], r["n"], r["arm"]))
    total, cell, t_start = len(cases) * len(args.arms), 0, time.time()
    print(f"{len(cases)} cases x {len(args.arms)} arms", flush=True)
    for obj, seed, n in cases:
        prompt = prompter.prompt(n, "", obj)[0]
        enc = gen.encode_prompts([prompt])
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        bands = split3(eps)
        with torch.no_grad():
            base = int(owl.count_loss(gen.decode(gen.generate_latents(eps, enc)), [obj],
                                      torch.zeros(1, dtype=torch.long))["hard"][0])
        for arm in args.arms:
            cell += 1
            if (obj, seed, n, arm) in done:
                continue
            names = arm.split(",")
            deltas = {b: torch.zeros_like(bands[b], requires_grad=True) for b in names}
            opt = torch.optim.Adam(list(deltas.values()), lr=args.lr)
            traj, hit, streak, t0 = [], None, 0, time.time()

            def make_z():
                return eps + sum(to_full(project(deltas[b], b), b) for b in names)

            for step in range(args.steps):
                z = make_z()
                img = gen.decode(gen.unroll(z, enc)[-1].x0_hat, grad=True)
                r = owl.count_loss(img, [obj], torch.tensor([n]))
                loss = balanced_rank_hinge(r["margins"][0], n, owl.p.margin)
                hard = int(r["hard"][0])
                with torch.no_grad():
                    dist = {b: float(project(deltas[b], b).norm() / bands[b].norm()) for b in names}
                traj.append({"step": step, "count": hard, "loss": float(loss.detach()), "d": dist})
                streak = streak + 1 if hard == n else 0
                if hard == n and hit is None:
                    hit = step
                if streak >= args.hold:
                    break
                grads = torch.autograd.grad(loss, list(deltas.values()))
                gn = torch.sqrt(sum((g ** 2).sum() for g in grads)).clamp_min(1e-12)
                opt.zero_grad(set_to_none=True)
                for d, g in zip(deltas.values(), grads):
                    d.grad = g / gn                                   # unit-length step over all edited bands
                opt.step()
                del img, r, loss, z
            with torch.no_grad():
                z = make_z()
                img = gen.decode(gen.generate_latents(z, enc))
                final = int(owl.count_loss(img, [obj], torch.zeros(1, dtype=torch.long))["hard"][0])
                dist = {b: round(float(project(deltas[b], b).norm() / bands[b].norm()), 3) for b in names}
            name = f"{obj}_s{seed}_n{n:02d}_{arm.replace(',', '-')}.png"
            save_image_grid(F.interpolate(img, scale_factor=0.5, mode="bilinear", antialias=True),
                            out / "images" / name, nrow=1)
            rec = {"object": obj, "seed": seed, "n": n, "arm": arm, "prompt": prompt, "base_count": base,
                   "first_hit": hit, "final_count": final, "best_err": min(abs(t["count"] - n) for t in traj),
                   "d_final": dist, "steps_run": len(traj), "sec": round(time.time() - t0, 1), "image": name,
                   "traj": traj}
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{cell}/{total}] {obj} s{seed} n={n} arm {arm}: base {base} -> final {final} (hit {hit}) "
                  f"d {dist}  {rec['sec']}s  elapsed {(time.time() - t_start) / 60:.1f} min", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
