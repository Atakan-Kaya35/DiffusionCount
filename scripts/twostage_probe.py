"""Two-stage pipeline, stage 1 probe: does SD-Turbo hit the count better with black silhouettes?

Stage 1 renders "{count} black {shape}" with the true count in the prompt, counted two ways:
connected black components (exact on a binary image) and OWLv2. Uses pool noises (seed 13579,
indices 0..7), never the held-out evaluation bank, so choosing a template here is not test-set
selection. Writes runs/twostage/stage1_probe.json and stage1_thumbs.npz.
"""
import json, os, sys, time
import numpy as np, torch

WT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/.claude/worktrees/cs485-gpu-setup-5bb57e"
sys.path.insert(0, WT); os.chdir(WT)
from countsampler.data.prompts import build_prompt
from countsampler.evaluation import build_hard_counter
from countsampler.evaluation.hard_counters import count_images
from countsampler.generator import FrozenTurboGenerator
from countsampler.utils.config import load_config
from countsampler.utils.misc import resolve_device, seed_everything, to_uint8_images

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/twostage"; os.makedirs(OUT, exist_ok=True)
T = list(range(1, 11)); NS = 8; POOL_SEED = 13579
SHAPES = ["cross", "triangle", "star", "diamond"]
TEMPLATES = {"flatlay": "a flat lay photo of {count} {color} {shape} on a white background",
             "icon": "a simple flat vector icon of {count} {color} {shape} on a plain white background",
             "cutout": "a flat lay photo of {count} {color} {shape} cut from paper on a white background",
             "matte": "a flat lay photo of {count} flat matte {color} {shape} on a white background, silhouettes",
             "felt": "a flat lay photo of {count} {color} felt {shape} on a white background"}
import argparse
ap = argparse.ArgumentParser(); ap.add_argument("--shapes", default=",".join(SHAPES))
ap.add_argument("--tpls", default="flatlay,icon"); ap.add_argument("--out", default="stage1")
A = ap.parse_args(); SHAPES = A.shapes.split(","); TEMPLATES = {k: TEMPLATES[k] for k in A.tpls.split(",")}

cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"],
                  ["data.include_count=true", "data.n_max=10", "generator.batch_chunk=1"])
seed_everything(int(cfg.experiment.seed)); dev = resolve_device(cfg.experiment.get("device", "auto"))
gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
owl = build_hard_counter("owlv2", device=gen.device, threshold=0.1, query_color=False)
col = build_hard_counter("color"); c, h, w = gen.latent_shape
noise = torch.randn(NS, c, h, w, generator=torch.Generator().manual_seed(POOL_SEED))
fmt, inc = cfg.data.get("count_format", "word"), True

rows, thumbs = [], {}
for tk, tpl in TEMPLATES.items():
    for sh in SHAPES:
        t0 = time.perf_counter(); jobs = [(s, n) for s in range(NS) for n in T]; imgs = {}
        for b in range(0, len(jobs), 8):
            jb = jobs[b:b + 8]
            P = [build_prompt(tpl, n, "black", sh, fmt, inc)[0] for _, n in jb]
            with torch.no_grad():
                u8 = to_uint8_images(gen.decode(gen.generate_latents(torch.stack([noise[s] for s, _ in jb]).to(dev),
                                                                     gen.encode_prompts(P))))
            oc = [float(r.count) for r in count_images(owl, list(u8), "black", sh)]
            for k, (s, n) in enumerate(jb):
                imgs[(s, n)] = u8[k]
                rows.append(dict(template=tk, shape=sh, seed=s, target=n, owl=oc[k],
                                 cc=float(col.count(u8[k], "black", sh).count)))
        thumbs[f"{tk}_{sh}"] = np.stack([np.stack([imgs[(s, n)][::4, ::4] for n in T]) for s in range(2)])
        sel = [r for r in rows if r["template"] == tk and r["shape"] == sh]
        print(f"  {tk:>7} {sh:>8}: MAE cc {np.mean([abs(r['cc'] - r['target']) for r in sel]):.2f}"
              f"  owl {np.mean([abs(r['owl'] - r['target']) for r in sel]):.2f}"
              f"  exact cc {np.mean([r['cc'] == r['target'] for r in sel]):.2f}"
              f"  owl {np.mean([r['owl'] == r['target'] for r in sel]):.2f}"
              f"  cc==owl {np.mean([r['cc'] == r['owl'] for r in sel]):.2f}  ({(time.perf_counter() - t0) / 60:.1f} min)",
              flush=True)
json.dump(rows, open(f"{OUT}/{A.out}_probe.json", "w"))
np.savez_compressed(f"{OUT}/{A.out}_thumbs.npz", **thumbs)
