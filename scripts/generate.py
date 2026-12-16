"""Qualitative grid: for each seed, a baseline row (z = ε) and one row per sampler checkpoint, counts as columns.

    python scripts/generate.py --ckpt runs/method_a/sampler_last.pt --color red --shape circle --out grid.png
    # noun prompts (Method M, the text has no number): compare checkpoints on chosen seeds
    python scripts/generate.py --ckpt runs/m_overfit_apples_n5_sdxl/sampler_step001000.pt runs/m_overfit_apples_n5_sdxl/sampler_last.pt --object apple --seeds 0 1 2 --counts 5 --out apples.png
"""
import argparse

import torch
from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.data.prompts import build_prompt_sampler
from countsampler.generator import FrozenTurboGenerator
from countsampler.training import load_sampler_checkpoint
from countsampler.utils.config import wrap
from countsampler.utils.misc import resolve_device, save_image_grid


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+", help="one or more sampler checkpoints (same generator)")
    ap.add_argument("--color", default="red")
    ap.add_argument("--shape", default="circle")
    ap.add_argument("--object", default=None, help="noun for prompt_mode=object runs, e.g. apple")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--counts", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out", default="grid.png")
    args = ap.parse_args()

    samplers, cfg = [], None
    for path in args.ckpt:
        s, ckpt = load_sampler_checkpoint(path)
        samplers.append(s)
        cfg = cfg or wrap(ckpt["config"])
    gen = FrozenTurboGenerator.from_config(cfg.generator, resolve_device(cfg.experiment.get("device", "auto")))
    samplers = [s.to(gen.device) for s in samplers]
    prompter = build_prompt_sampler(cfg.data)
    color, shape = ("", args.object) if args.object else (args.color, args.shape)
    rows = [None] + samplers                                  # None = baseline (z = ε)
    eps, prompts, ns, which = [], [], [], []
    for s in args.seeds:
        e = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(s))
        for r in range(len(rows)):
            for n in args.counts:
                eps.append(e)
                prompts.append(prompter.prompt(n, color, shape)[0])
                ns.append(n)
                which.append(r)
    eps = torch.cat(eps).to(gen.device)
    enc = gen.encode_prompts(prompts)
    n_t = torch.tensor(ns, device=gen.device)
    z = eps.clone()
    for r, sampler in enumerate(rows):
        if sampler is not None:
            idx = torch.tensor([i for i, w in enumerate(which) if w == r], device=gen.device)
            z[idx] = sampler(eps[idx], n_t[idx], enc.pooled[idx].float())
    imgs = gen.decode(gen.generate_latents(z, enc))
    nrow = len(args.counts) if len(args.counts) > 1 else len(rows)
    save_image_grid(torch.nn.functional.interpolate(imgs, scale_factor=0.5, mode="bilinear", antialias=True),
                    args.out, nrow=nrow)
    print(f"saved {args.out}  (prompt: '{prompts[0]}'; rows/columns: seeds x [baseline, "
          + ", ".join(args.ckpt) + "])")


if __name__ == "__main__":
    main()
