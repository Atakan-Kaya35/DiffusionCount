"""Few-shot new cells: how cheaply can a cell the shared Δφ never saw be added?

Zero-shot transfer failed (RESULTS.md A.3). Here each held-out cell gets a TINY pool - the first
m of its 128 pool noises, i.e. m x 10 renders - and Δφ is fitted to it in two ways:

  ft<m>       start from the 20-cell shared model, fine-tune S steps on this cell's targets
  scratch<m>  same pool, same steps, zero-initialised Δφ (the control: does the shared init help?)

Single best reference per n from the tiny pool, slerp target at 0.85, true number in the prompt.
Scored on the usual held-out bank. The full 128-pool rows were rendered earlier; restricting to
i < m reproduces exactly what a fresh m-noise pool would have produced (same seeded stream).

Writes runs/specmain/<cell>/eval_fewshot.json.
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
T = list(range(1, 11)); SEEDS = 8; EVAL_SEED = 24680; POOL_SEED = 13579; BL = 0.85
ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="yellow/star,purple/diamond,orange/cross,green/triangle")
ap.add_argument("--m", default="16,32"); ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--init", default=f"{OUT}/shared_h4_24_s36k_bl85.pt")
args = ap.parse_args()
cells = [tuple(x.split("/")) for x in args.cells.split(",")]; MS = [int(x) for x in args.m.split(",")]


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
pool = torch.randn(128, c, h, w, generator=torch.Generator().manual_seed(POOL_SEED))
eps_ev = torch.randn(SEEDS, c, h, w, generator=torch.Generator().manual_seed(EVAL_SEED))
scfg = dict(cfg.sampler); scfg["norm_preserve"] = True
NN = torch.tensor(T, device=dev)

for cl, sh in cells:
    t0 = time.perf_counter(); d = f"{OUT}/{cl}_{sh}"
    P = {n: ps.prompt(n, cl, sh)[0] for n in T}
    CB = torch.stack([gen.encode_prompts([P[n]]).pooled[0].float() for n in T])
    prow = json.load(open(f"{d}/pool.json"))["rows"]
    rows = []
    for m in MS:
        sub = [r for r in prow if r["i"] < m]
        R = torch.stack([pool[min((r for r in sub if r["n"] == n), key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n), r["i"]))["i"]] for n in T]).to(dev)
        for init in ("ft", "scratch"):
            net = build_sampler(scfg, c, CB.shape[1]).to(dev)
            if init == "ft": net.load_state_dict(torch.load(args.init))
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4 if init == "ft" else 2e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps); g = torch.Generator().manual_seed(7)
            for step in range(args.steps):
                j = torch.randint(0, len(T), (16,), generator=g).to(dev); e = torch.randn(16, c, h, w, generator=g).to(dev)
                loss = F.mse_loss(net(e, NN[j], CB[j]), slerp_b(e, R[j], BL))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            net.eval(); tag = f"{init}{m}"
            pairs = [(s, n) for s in range(SEEDS) for n in T]; sel = []
            for b in range(0, len(pairs), 8):
                pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev); j = torch.tensor([n - 1 for _, n in pb], device=dev)
                with torch.no_grad():
                    u8 = to_uint8_images(gen.decode(gen.generate_latents(net(e, NN[j], CB[j]), gen.encode_prompts([P[n] for _, n in pb]))))
                oc = [float(r.count) for r in count_images(owl, list(u8), cl, sh)]
                for k, (s, n) in enumerate(pb):
                    sel.append(dict(color=cl, shape=sh, arm=tag, m=m, seed=s, target=n, owl=oc[k], col=float(col.count(u8[k], cl, sh).count)))
            rows += sel
            print(f"  {cl}/{sh:9s} {tag:>10}: MAE {np.mean([abs(r['owl'] - r['target']) for r in sel]):.2f}"
                  f"  exact {np.mean([r['owl'] == r['target'] for r in sel]):.2f}", flush=True)
    json.dump(rows, open(f"{d}/eval_fewshot.json", "w"), indent=1)
    print(f"  {cl}/{sh} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
