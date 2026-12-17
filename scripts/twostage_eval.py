"""Two-stage pipeline: black silhouettes first, then repaint in colour (SDEdit in latent space).

  stage 1  L1 = G(ε, "…{count} black {shape}…")                     true count in the prompt
  stage 2  x_t = √ᾱ_t · L1 + √(1−ᾱ_t) · ε ;  L2 = x̂0(x_t, t, "…{count} {colour} {shape}…")

The repaint strength is the timestep t: low t keeps the silhouette layout (and its grey), high t
recolours but may re-draw the shapes. Evaluated on the held-out bank (24680, 8 seeds) exactly like
spec_main/spec_multi, so the number-in-prompt arm is read from armcache/prompt.json, not re-rendered.
Writes runs/specmain/<cell>/armcache/twostage_<tpl>_t<t>.{json,npz}.
"""
import argparse, json, os, sys, time
import numpy as np, torch

WT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/.claude/worktrees/cs485-gpu-setup-5bb57e"
sys.path.insert(0, WT); os.chdir(WT)
from countsampler.data.prompts import build_prompt
from countsampler.evaluation import build_hard_counter
from countsampler.evaluation.hard_counters import count_images
from countsampler.evaluation.metrics import ClipScorer
from countsampler.generator import FrozenTurboGenerator
from countsampler.utils.config import load_config
from countsampler.utils.misc import resolve_device, seed_everything, to_uint8_images

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
T = list(range(1, 11)); SEEDS = 8; EVAL_SEED = 24680
COLOUR_TPL = "a flat lay photo of {count} {color} {shape} on a white background"
SIL_TPL = {"flatlay": COLOUR_TPL,
           "icon": "a simple flat vector icon of {count} {color} {shape} on a plain white background"}
ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="red/cross,red/triangle,green/cross")
ap.add_argument("--tpl", default="flatlay"); ap.add_argument("--ts", default="500,700,850")
ap.add_argument("--l1", default="", help="armcache key in runs/specmain/black_<shape> whose saved latents replace stage 1")
ap.add_argument("--paint", action="store_true", help="fill the black silhouette pixels with the target colour before SDEdit")
ap.add_argument("--baseline", action="store_true", help="also render the one-stage prompt-only arm into armcache/prompt (skipped if cached)")
args = ap.parse_args(); TS = [int(t) for t in args.ts.split(",")]

cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"],
                  ["data.include_count=true", "data.n_max=10", "generator.batch_chunk=1"])
seed_everything(int(cfg.experiment.seed)); dev = resolve_device(cfg.experiment.get("device", "auto"))
gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
owl = build_hard_counter("owlv2", device=gen.device, threshold=0.1, query_color=False)
col = build_hard_counter("color"); clip = ClipScorer(device=dev); c, h, w = gen.latent_shape
eps_ev = torch.randn(SEEDS, c, h, w, generator=torch.Generator().manual_seed(EVAL_SEED))
fmt = cfg.data.get("count_format", "word")
pairs = [(s, n) for s in range(SEEDS) for n in T]

for cell in args.cells.split(","):
    colour, shape = cell.split("/"); d = f"{OUT}/{colour}_{shape}"; t0 = time.perf_counter()
    os.makedirs(f"{d}/armcache", exist_ok=True)
    if args.baseline and not os.path.exists(f"{d}/armcache/prompt.json"):  # one-stage prompt-only reference arm
        rows, imgs = [], {}
        for b in range(0, len(pairs), 8):
            pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
            P = [build_prompt(COLOUR_TPL, n, colour, shape, fmt, True)[0] for _, n in pb]
            with torch.no_grad():
                u8 = to_uint8_images(gen.decode(gen.generate_latents(e, gen.encode_prompts(P))))
            oc = [float(r.count) for r in count_images(owl, list(u8), colour, shape)]
            cs = clip(u8, [f"a {colour} {shape}"] * len(pb))
            for k, (s, n) in enumerate(pb):
                imgs[(s, n)] = u8[k]
                rows.append(dict(color=colour, shape=shape, arm="prompt", seed=s, target=n, owl=oc[k],
                                 col=float(col.count(u8[k], colour, shape).count), clip=float(cs[k]), ref=-1))
        div = float(np.mean([np.stack([imgs[(s, n)].astype(np.float32) for s in range(SEEDS)]).std(axis=0).mean() for n in T]))
        for r in rows: r["div"] = div
        json.dump(rows, open(f"{d}/armcache/prompt.json", "w"))
        np.savez_compressed(f"{d}/armcache/prompt.npz", t=np.stack([np.stack([imgs[(s, n)][::2, ::2] for n in T]) for s in range(3)]))
        print(f"  {cell} prompt: MAE owl {np.mean([abs(r['owl'] - r['target']) for r in rows]):.2f}"
              f"  exact {np.mean([r['owl'] == r['target'] for r in rows]):.2f}  clip {np.mean([r['clip'] for r in rows]):.2f}", flush=True)
    # stage 1 once per cell: latents + silhouette counts
    L1, s1 = {}, {}
    L1src = torch.load(f"{OUT}/black_{shape}/armcache/{args.l1}_latents.pt") if args.l1 else None
    RGB = {"red": (200, 30, 35), "green": (40, 150, 60), "blue": (35, 70, 200), "yellow": (235, 205, 40),
           "orange": (240, 130, 30), "purple": (130, 50, 170)}[colour]
    for b in range(0, len(pairs), 8):
        pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
        P = [build_prompt(SIL_TPL[args.tpl], n, "black", shape, fmt, True)[0] for _, n in pb]
        with torch.no_grad():
            if args.l1:
                lat = torch.stack([L1src[p_] for p_ in pb]).float().to(dev)
            else:
                lat = gen.generate_latents(e, gen.encode_prompts(P))
            u8 = to_uint8_images(gen.decode(lat))
        if args.paint:  # colour in: silhouette pixels -> target colour, keeping their shading as a darkening factor
            from scipy import ndimage
            pu8 = u8.copy()
            for k in range(len(pb)):
                m = ndimage.binary_dilation(u8[k].max(-1) < 110, iterations=1)
                shade = (u8[k][m].astype(np.float32).mean(-1, keepdims=True) / 110.0).clip(0, 1) * 0.35 + 0.65
                pu8[k][m] = (np.array(RGB, np.float32) * shade).astype(np.uint8)
            x = torch.from_numpy(pu8).permute(0, 3, 1, 2).float().div(127.5).sub(1)
            lat = gen.encode_images(x.to(dev))
        for k, (s, n) in enumerate(pb):
            L1[(s, n)] = lat[k].cpu(); s1[(s, n)] = float(col.count(u8[k], "black", shape).count)
    print(f"  {cell} stage 1: silhouette MAE {np.mean([abs(s1[p] - p[1]) for p in pairs]):.2f}"
          f"  exact {np.mean([s1[p] == p[1] for p in pairs]):.2f}", flush=True)
    for t in TS:
        key = f"twostage_{'paint' if args.paint else args.tpl}{'_' + args.l1 if args.l1 else ''}_t{t}"; rows, imgs = [], {}
        if os.path.exists(f"{d}/armcache/{key}.json"):  # already evaluated: reuse, never re-render
            rows = json.load(open(f"{d}/armcache/{key}.json"))
            print(f"  {cell} t={t} (cached): MAE owl {np.mean([abs(r['owl'] - r['target']) for r in rows]):.2f}"
                  f"  exact {np.mean([r['owl'] == r['target'] for r in rows]):.2f}  clip {np.mean([r['clip'] for r in rows]):.2f}"
                  f"  kept-count {np.mean([r['owl'] == r['sil'] for r in rows]):.2f}", flush=True)
            continue
        ab = gen.alpha_bar(max(t, 1))
        for b in range(0, len(pairs), 8):
            pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
            x1 = torch.stack([L1[p] for p in pb]).to(dev)
            P = [build_prompt(COLOUR_TPL, n, colour, shape, fmt, True)[0] for _, n in pb]
            with torch.no_grad():
                x_t = ab.sqrt() * x1 + (1 - ab).sqrt() * e
                enc = gen.encode_prompts(P)
                lat = x1 if t == 0 else torch.cat([gen.forward_at(x_t[i:i + 1], t, type(enc)(enc.hidden[i:i + 1], enc.pooled[i:i + 1], None)).x0_hat
                                 for i in range(len(pb))])
                u8 = to_uint8_images(gen.decode(lat))
            oc = [float(r.count) for r in count_images(owl, list(u8), colour, shape)]
            cs = clip(u8, [f"a {colour} {shape}"] * len(pb))
            for k, (s, n) in enumerate(pb):
                imgs[(s, n)] = u8[k]
                rows.append(dict(color=colour, shape=shape, arm=key, seed=s, target=n, owl=oc[k],
                                 col=float(col.count(u8[k], colour, shape).count), clip=float(cs[k]),
                                 sil=s1[(s, n)], ref=-1))
        div = float(np.mean([np.stack([imgs[(s, n)].astype(np.float32) for s in range(SEEDS)]).std(axis=0).mean() for n in T]))
        for r in rows: r["div"] = div
        json.dump(rows, open(f"{d}/armcache/{key}.json", "w"))
        np.savez_compressed(f"{d}/armcache/{key}.npz",
                            t=np.stack([np.stack([imgs[(s, n)][::2, ::2] for n in T]) for s in range(3)]))
        print(f"  {cell} t={t}: MAE owl {np.mean([abs(r['owl'] - r['target']) for r in rows]):.2f}"
              f"  col {np.mean([abs(r['col'] - r['target']) for r in rows]):.2f}"
              f"  exact {np.mean([r['owl'] == r['target'] for r in rows]):.2f}  div {div:.1f}"
              f"  clip {np.mean([r['clip'] for r in rows]):.2f}"
              f"  kept-count {np.mean([r['owl'] == r['sil'] for r in rows]):.2f}", flush=True)
    print(f"  {cell} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
