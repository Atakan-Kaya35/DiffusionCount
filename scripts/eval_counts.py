"""OWLv2 count table: prompt alone (z = ε) vs one or more sampler checkpoints, per seed and n.

    python scripts/eval_counts.py --ckpt runs/m_overfit_8seeds_apple_sdxl/sampler_last.pt \\
        --object apple --seeds 0 1 2 3 4 5 6 7 --counts 1 2 3 4 5 6 7 8 9 10 --out runs/eval_overfit

Writes <out>/counts.json (one record per seed, n, row) and prints exact / mean |error| per n.
Prompts come from the checkpoint's own config (so "{count} {object}" runs get "five apples").
"""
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
from countsampler.utils.misc import resolve_device, save_image_grid


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, nargs="+")
    ap.add_argument("--object", default="apple")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    ap.add_argument("--counts", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--out", default="runs/eval_counts")
    ap.add_argument("--grid", type=int, default=1, help="1 = save one image sheet per seed")
    args = ap.parse_args()

    samplers, cfg = [], None
    for path in args.ckpt:
        s, ckpt = load_sampler_checkpoint(path)
        samplers.append(s.eval())
        cfg = cfg or wrap(ckpt["config"])
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    samplers = [s.to(device) for s in samplers]
    owl = OwlCountCritic(device=device, gradient_checkpointing=False)
    prompter = build_prompt_sampler(cfg.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = [Path(p).stem for p in args.ckpt]          # run_dir/stem when two checkpoints share a file name
    rows = ["prompt"] + [f"{Path(p).parent.name}/{s}" if stems.count(s) > 1 else s for p, s in zip(args.ckpt, stems)]
    recs = []
    for seed in args.seeds:
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        sheet = []
        for r, sampler in enumerate([None] + samplers):
            for n in args.counts:
                enc = gen.encode_prompts([prompter.prompt(n, "", args.object)[0]])
                z = eps if sampler is None else sampler(eps, torch.tensor([n], device=device))
                img = gen.decode(gen.generate_latents(z, enc))
                k = int(owl.count_loss(img, [args.object], torch.zeros(1, dtype=torch.long))["hard"][0])
                recs.append({"seed": seed, "n": n, "row": rows[r], "count": k})
                sheet.append(F.interpolate(img, scale_factor=0.25, mode="bilinear", antialias=True))
        if args.grid:
            save_image_grid(torch.cat(sheet), out / f"seed{seed}.png", nrow=len(args.counts))
        print(f"seed {seed}: " + " | ".join(
            f"{row}: " + " ".join(str(x["count"]) for x in recs if x["seed"] == seed and x["row"] == row)
            for row in rows), flush=True)
    (out / "counts.json").write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print("\nexact (out of %d seeds) / mean |error| per n" % len(args.seeds))
    print("n      " + "  ".join(f"{row:>18s}" for row in rows))
    for n in args.counts:
        cells = []
        for row in rows:
            xs = [x["count"] for x in recs if x["n"] == n and x["row"] == row]
            cells.append(f"{sum(c == n for c in xs):3d} / {sum(abs(c - n) for c in xs) / len(xs):5.2f}".rjust(18))
        print(f"{n:<6d} " + "  ".join(cells))
    for row in rows:
        xs = [x for x in recs if x["row"] == row]
        print(f"total {row}: exact {sum(x['count'] == x['n'] for x in xs)}/{len(xs)}, "
              f"mean |err| {sum(abs(x['count'] - x['n']) for x in xs) / len(xs):.2f}")


if __name__ == "__main__":
    main()
