"""Image-quality scores for pool images, to pick references that are right-count AND clean.

Pool images were only counted, never stored, so this re-renders the pool (same seeded noises and
prompts, so identical images) and records per image:

  clip    CLIP similarity to the count-free text "a {colour} {shape}" (shape faithfulness)
  border  fraction of the shape-colour mask lying in an 8-px frame (objects cut at the edge)
  cv      coefficient of variation of colour-component areas (fragments / merged blobs)

Also saves 64-px thumbnails of every candidate reference (both counters within 2 of n) so the
metrics can be checked by eye before they are trusted.

Writes runs/specmain/<cell>/pool_quality.json and cand_thumbs.npz.
"""
import argparse, json, os, sys, time
import numpy as np, torch

WT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/.claude/worktrees/cs485-gpu-setup-5bb57e"
sys.path.insert(0, WT); os.chdir(WT)
from countsampler.data.prompts import PromptSampler
from countsampler.evaluation import build_hard_counter
from countsampler.evaluation.metrics import ClipScorer
from countsampler.generator import FrozenTurboGenerator
from countsampler.utils.config import load_config
from countsampler.utils.misc import resolve_device, seed_everything, to_uint8_images

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
T = list(range(1, 11)); POOL_SEED = 13579
ap = argparse.ArgumentParser(); ap.add_argument("--cells", required=True); ap.add_argument("--pool", type=int, default=128)
args = ap.parse_args(); cells = [tuple(x.split("/")) for x in args.cells.split(",")]

FLAT = 'data.templates=["a flat lay photo of {count} {color} {shape} on a white background"]'
cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"],
                  [FLAT, "data.include_count=true", "data.n_max=10", "generator.batch_chunk=1"])
seed_everything(int(cfg.experiment.seed)); dev = resolve_device(cfg.experiment.get("device", "auto"))
gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
col = build_hard_counter("color"); clip = ClipScorer(device=dev); ps = PromptSampler(cfg.data)
c, h, w = gen.latent_shape
pool = torch.randn(args.pool, c, h, w, generator=torch.Generator().manual_seed(POOL_SEED))


def quality(u8, color, shape_word):
    m = col.mask(u8, color).astype(bool)
    frame = np.ones_like(m); frame[8:-8, 8:-8] = False
    border = float(m[frame].sum() / max(m.sum(), 1))
    areas = np.array(col.count(u8, color, shape_word).areas or [0.0])
    cv = float(areas.std() / areas.mean()) if areas.mean() > 0 else 9.0
    return border, cv


for cl, sh in cells:
    t0 = time.perf_counter(); d = f"{OUT}/{cl}_{sh}"
    P = {n: ps.prompt(n, cl, sh)[0] for n in T}
    prow = {(r["i"], r["n"]): r for r in json.load(open(f"{d}/pool.json"))["rows"] if r["i"] < args.pool}
    jobs = [(i, n) for n in T for i in range(args.pool)]
    out, thumbs = [], {}
    for b in range(0, len(jobs), 8):
        jb = jobs[b:b + 8]
        with torch.no_grad():
            u8 = to_uint8_images(gen.decode(gen.generate_latents(torch.stack([pool[i] for i, _ in jb]).to(dev),
                                                                 gen.encode_prompts([P[n] for _, n in jb]))))
        cs = clip(u8, [f"a {cl} {sh}"] * len(jb))
        for k, (i, n) in enumerate(jb):
            br, cv = quality(u8[k], cl, sh)
            r = dict(prow[(i, n)], clip=float(cs[k]), border=br, cv=cv)
            out.append(r)
            if abs(r["owl"] - n) + abs(r["col"] - n) <= 2:
                thumbs[f"{n}_{i}"] = u8[k][::8, ::8]
        if (b // 8) % 40 == 0:
            print(f"  {cl}/{sh} {b + len(jb)}/{len(jobs)} {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    json.dump(out, open(f"{d}/pool_quality.json", "w"))
    np.savez_compressed(f"{d}/cand_thumbs.npz", **thumbs)
    a = np.array([[r["clip"], r["border"], r["cv"]] for r in out])
    print(f"  {cl}/{sh} done ({(time.perf_counter() - t0) / 60:.1f} min)  clip {a[:, 0].mean():.1f}±{a[:, 0].std():.1f}"
          f"  border {a[:, 1].mean():.2f}  cv {a[:, 2].mean():.2f}  candidates {len(thumbs)}", flush=True)
