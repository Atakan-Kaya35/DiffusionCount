"""One shared Δφ across cells, tested on held-out cells (spec §7: held-out shapes).

In the count-free ablation a Δφ fitted on some cells did not transfer to others. In the spec's
main setup the prompt carries the number and the colour/shape, so c̄ = pooled(p_n) tells Δφ both
what and how many. This trains ONE Δφ on the training cells (single best reference per (cell, n),
slerp target at the blend), and evaluates it on all ten, held-out ones included. No routing: a
reference index has no meaning on a cell whose pool was never generated.

Held out by default:
  red/triangle   - the only triangle cell: an unseen SHAPE
  yellow/cross   - the only yellow cell:   an unseen COLOUR
  blue/diamond   - blue and diamond both seen, never together: an unseen COMBINATION

Writes runs/specmain/<cell>/eval_shared_<tag>.json and thumbs_shared_<tag>.npz (arm "shared<bl>").
"""
import argparse, json, os, sys, time
import numpy as np, torch
import torch.nn.functional as F

WT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/.claude/worktrees/cs485-gpu-setup-5bb57e"
sys.path.insert(0, WT); os.chdir(WT)
from countsampler.data.prompts import PromptSampler
from countsampler.evaluation import build_hard_counter
from countsampler.evaluation.hard_counters import count_images
from countsampler.generator import FrozenTurboGenerator
from countsampler.novel.shared import build_sampler
from countsampler.utils.config import load_config
from countsampler.utils.misc import resolve_device, seed_everything, to_uint8_images

OUT = r"C:/Users/atakan/Documents/School/CS485/DiffusionCount/runs/specmain"
T = list(range(1, 11)); SEEDS = 8; EVAL_SEED = 24680; POOL_SEED = 13579
CELLS = [("red", "cross"), ("blue", "cross"), ("green", "cross"), ("yellow", "cross"),
         ("red", "star"), ("blue", "star"), ("green", "star"),
         ("red", "diamond"), ("blue", "diamond"), ("red", "triangle")]
ap = argparse.ArgumentParser()
ap.add_argument("--heldout", default="red/triangle,yellow/cross,blue/diamond")
ap.add_argument("--blend", type=float, default=0.85); ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--pool", type=int, default=128); ap.add_argument("--tag", default="h3")
args = ap.parse_args(); BL = args.blend
if os.environ.get("ALLCELLS"):  # every cell with a full pool and a prompt baseline on disk
    import glob
    CELLS = sorted(tuple(os.path.basename(d.rstrip("/\\")).split("_")) for d in glob.glob(f"{OUT}/*_*/")
                   if os.path.exists(f"{d}/eval.json") and os.path.exists(f"{d}/pool.json")
                   and json.load(open(f"{d}/pool.json"))["n_pool"] >= args.pool)
HELD = [tuple(x.split("/")) for x in args.heldout.split(",") if x]
assert all(hc in CELLS for hc in HELD), f"held-out cell missing: {HELD}"
TRAIN = [c for c in CELLS if c not in HELD]


def slerp_b(a, b, t):
    af, bf = a.flatten(1).float(), b.flatten(1).float()
    an, bn = af / af.norm(dim=1, keepdim=True), bf / bf.norm(dim=1, keepdim=True)
    om = torch.acos((an * bn).sum(1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)); s = torch.sin(om)
    return ((torch.sin((1 - t) * om) / s) * af + (torch.sin(t * om) / s) * bf).view_as(a)


FLAT = 'data.templates=["a flat lay photo of {count} {color} {shape} on a white background"]'
cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"],
                  [FLAT, "data.include_count=true", "data.n_max=10", "generator.batch_chunk=1"])
seed_everything(int(cfg.experiment.seed)); dev = resolve_device(cfg.experiment.get("device", "auto"))
gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
owl = build_hard_counter("owlv2", device=gen.device, threshold=0.1, query_color=False)
col = build_hard_counter("color"); ps = PromptSampler(cfg.data); c, h, w = gen.latent_shape
pool = torch.randn(args.pool, c, h, w, generator=torch.Generator().manual_seed(POOL_SEED))
eps_ev = torch.randn(SEEDS, c, h, w, generator=torch.Generator().manual_seed(EVAL_SEED))
scfg = dict(cfg.sampler); scfg["norm_preserve"] = True

P = {(cl, sh, n): ps.prompt(n, cl, sh)[0] for cl, sh in CELLS for n in T}
CB = {k: gen.encode_prompts([p]).pooled[0].float() for k, p in P.items()}

# training targets: best single reference per (train cell, n); the held-out pools are never read
R, CBt, NNt = [], [], []
for cl, sh in TRAIN:
    pj = json.load(open(f"{OUT}/{cl}_{sh}/pool.json")); assert pj["n_pool"] >= args.pool
    prow = [r for r in pj["rows"] if r["i"] < args.pool]
    for n in T:
        best = min((r for r in prow if r["n"] == n), key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n), r["i"]))
        R.append(pool[best["i"]]); CBt.append(CB[(cl, sh, n)]); NNt.append(n)
R = torch.stack(R).to(dev); CBt = torch.stack(CBt); NNt = torch.tensor(NNt, device=dev)
print(f"  training on {len(TRAIN)} cells ({len(R)} (cell, n) targets); held out: {HELD}", flush=True)

f = f"{OUT}/shared_{args.tag}_bl{int(BL * 100)}.pt"
net = build_sampler(scfg, c, CBt.shape[1]).to(dev)
if os.path.exists(f):
    net.load_state_dict(torch.load(f))
else:
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps); g = torch.Generator().manual_seed(7)
    for step in range(args.steps):
        j = torch.randint(0, len(R), (16,), generator=g).to(dev); e = torch.randn(16, c, h, w, generator=g).to(dev)
        loss = F.mse_loss(net(e, NNt[j], CBt[j]), slerp_b(e, R[j], BL))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 3000 == 0: print(f"  step {step} loss {loss.item():.4f}", flush=True)
    torch.save(net.state_dict(), f); print(f"  trained ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
net.eval()

tag = f"shared{int(BL * 100)}"
for cl, sh in CELLS:
    rows, imgs = [], {}
    pairs = [(s, n) for s in range(SEEDS) for n in T]
    for b in range(0, len(pairs), 8):
        pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
        with torch.no_grad():
            z = net(e, torch.tensor([n for _, n in pb], device=dev), torch.stack([CB[(cl, sh, n)] for _, n in pb]))
            u8 = to_uint8_images(gen.decode(gen.generate_latents(z, gen.encode_prompts([P[(cl, sh, n)] for _, n in pb]))))
        oc = [float(r.count) for r in count_images(owl, list(u8), cl, sh)]
        for k, (s, n) in enumerate(pb):
            imgs[(s, n)] = u8[k]
            rows.append(dict(color=cl, shape=sh, arm=tag, seed=s, target=n, owl=oc[k],
                             col=float(col.count(u8[k], cl, sh).count), heldout=(cl, sh) in HELD))
    div = float(np.mean([np.stack([imgs[(s, n)].astype(np.float32) for s in range(SEEDS)]).std(axis=0).mean() for n in T]))
    for r in rows: r["div"] = div
    d = f"{OUT}/{cl}_{sh}"
    json.dump(rows, open(f"{d}/eval_shared_{args.tag}.json", "w"), indent=1)
    np.savez_compressed(f"{d}/thumbs_shared_{args.tag}.npz", **{f"{tag}_s{s}": np.stack([imgs[(s, n)][::2, ::2] for n in T]) for s in range(3)})
    base = [r for r in json.load(open(f"{d}/eval.json")) if r["arm"] == "prompt"]
    print(f"  {cl}/{sh:9s} {'HELD-OUT' if (cl, sh) in HELD else 'train   '}  shared MAE {np.mean([abs(r['owl'] - r['target']) for r in rows]):.2f}"
          f" (prompt {np.mean([abs(r['owl'] - r['target']) for r in base]):.2f})  exact {np.mean([r['owl'] == r['target'] for r in rows]):.2f}  div {div:.1f}", flush=True)
print("  done", flush=True)
