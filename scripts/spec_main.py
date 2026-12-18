"""The spec's MAIN configuration: the true count in the prompt, counts 1-10, Δφ on the noise.

Everything published so far is the spec's §7 *ablation* (number removed from the prompt), which
forced the band up to 10-28 because the count-free prompt never draws fewer than 8 objects. The
spec's main setting (§1) is p_n = "n red circles" with n in 1..N_max=10, and Δφ edits the noise
on top of that prompt. The prompt carries the TRUE requested number - never a different number
chosen to steer the output - so this is not the rejected "ask for another number" tactic.

Per cell (colour, shape), three phases:

  pool   render N_POOL noises under every prompt p_n, n = 1..10, count each image with both
         counters. The same noise bank for every n (spec §9: same ε for all counts).
  fit    for each n pick the pool noise whose image both counters read closest to n; distill
         Δφ to reproduce slerp(ε, r_n, blend) by plain regression (as in percell_calibrate_v2).
  eval   held-out seed bank 24680, 8 seeds x n = 1..10, arms:
           prompt      true number in the prompt, untouched noise  (the baseline)
           dphi@b      same prompt, noise from Δφ at blend b

Writes runs/specmain/<cell>/{pool.json, sampler_bl*.pt, eval.json, thumbs.npz}.
"""
import argparse, json, os, sys, time
import numpy as np, torch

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
T = list(range(1, 11)); SEEDS = 8; EVAL_SEED = 24680; POOL_SEED = 13579; STEPS = 4000
CELLS = [("red", "cross"), ("blue", "cross"), ("green", "cross"), ("yellow", "cross"),
         ("red", "star"), ("blue", "star"), ("green", "star"),
         ("red", "diamond"), ("blue", "diamond"), ("red", "triangle")]

ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="all", help="comma list like red/cross,blue/star")
ap.add_argument("--pool", type=int, default=48)
ap.add_argument("--blends", default="0.6,0.85")
args = ap.parse_args()
cells = CELLS if args.cells == "all" else [tuple(x.split("/")) for x in args.cells.split(",")]
BLENDS = [float(b) for b in args.blends.split(",") if b]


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
assert ps.prompt(3, "red", "cross")[0] != ps.prompt(7, "red", "cross")[0], "prompt must carry n"


def render(z, prompts, color, shape):
    with torch.no_grad():
        u8 = to_uint8_images(gen.decode(gen.generate_latents(z.to(dev), gen.encode_prompts(prompts))))
    oc = [float(r.count) for r in count_images(owl, list(u8), color, shape)]
    cc = [float(col.count(u8[k], color, shape).count) for k in range(len(u8))]
    return u8, oc, cc


for color, shape in cells:
    t0 = time.perf_counter(); d = f"{OUT}/{color}_{shape}"; os.makedirs(d, exist_ok=True)
    P = {n: ps.prompt(n, color, shape)[0] for n in T}

    # ---- pool ----
    pj = f"{d}/pool.json"
    if os.path.exists(pj) and json.load(open(pj))["n_pool"] == args.pool:
        prow = json.load(open(pj))["rows"]
    else:
        prow, jobs = [], [(i, n) for n in T for i in range(args.pool)]
        for b in range(0, len(jobs), 8):
            jb = jobs[b:b + 8]
            _, oc, cc = render(torch.stack([pool[i] for i, _ in jb]), [P[n] for _, n in jb], color, shape)
            prow += [dict(i=i, n=n, owl=oc[k], col=cc[k]) for k, (i, n) in enumerate(jb)]
            if (b // 8) % 10 == 0:
                print(f"  pool {b + len(jb)}/{len(jobs)}  {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
        json.dump(dict(n_pool=args.pool, rows=prow), open(pj, "w"))
    refs, refinfo = {}, {}
    for n in T:
        cand = sorted([r for r in prow if r["n"] == n], key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n), r["i"]))
        refs[n] = cand[0]["i"]; refinfo[n] = (cand[0]["owl"], cand[0]["col"])
        exact = np.mean([r["owl"] == n for r in prow if r["n"] == n])
        print(f"  {color}/{shape} n={n:2d}  ref#{refs[n]:2d} owl/col={refinfo[n]}  pool exact-rate {exact:.2f}", flush=True)
    R = torch.stack([pool[refs[n]] for n in T]).to(dev); NN = torch.tensor(T, device=dev)
    cb_all = torch.stack([gen.encode_prompts([P[n]]).pooled[0].float() for n in T])  # c̄ depends on n here

    # ---- fit ----
    nets = {}
    for bl in BLENDS:
        f = f"{d}/sampler_bl{int(bl * 100)}.pt"; net = build_sampler(scfg, c, cb_all.shape[1]).to(dev)
        if os.path.exists(f):
            net.load_state_dict(torch.load(f)); net.eval(); nets[bl] = net; continue
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS); g = torch.Generator().manual_seed(7)
        for step in range(STEPS):
            j = torch.randint(0, len(T), (16,), generator=g); e = torch.randn(16, c, h, w, generator=g).to(dev)
            loss = torch.nn.functional.mse_loss(net(e, NN[j], cb_all[j]), slerp_b(e, R[j], bl))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        net.eval(); torch.save(net.state_dict(), f); nets[bl] = net

    # ---- eval ----
    rows, thumbs = [], {}
    pairs = [(s, n) for s in range(SEEDS) for n in T]
    arms = [("prompt", None)] + [(f"dphi{int(b * 100)}", nets[b]) for b in BLENDS]
    for tag, net in arms:
        imgs = {}
        for b in range(0, len(pairs), 8):
            pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
            if net is not None:
                with torch.no_grad():
                    idx = torch.tensor([n - 1 for _, n in pb], device=dev)
                    e = net(e, NN[idx], cb_all[idx])
            u8, oc, cc = render(e, [P[n] for _, n in pb], color, shape)
            for k, (s, n) in enumerate(pb):
                imgs[(s, n)] = u8[k]
                rows.append(dict(color=color, shape=shape, arm=tag, seed=s, target=n, owl=oc[k], col=cc[k]))
        div = float(np.mean([np.stack([imgs[(s, n)].astype(np.float32) for s in range(SEEDS)]).std(axis=0).mean() for n in T]))
        for r in rows:
            if r["arm"] == tag: r["div"] = div
        for s in range(3):
            thumbs[f"{tag}_s{s}"] = np.stack([imgs[(s, n)][::2, ::2] for n in T])
        sel = [r for r in rows if r["arm"] == tag]
        print(f"  {color}/{shape} {tag:>8}: MAE owl {np.mean([abs(r['owl'] - r['target']) for r in sel]):.2f}"
              f"  col {np.mean([abs(r['col'] - r['target']) for r in sel]):.2f}"
              f"  exact {np.mean([r['owl'] == r['target'] for r in sel]):.2f}  div {div:.1f}", flush=True)
    json.dump(rows, open(f"{d}/eval.json", "w"), indent=1)
    np.savez_compressed(f"{d}/thumbs.npz", **thumbs)
    print(f"  {color}/{shape} done ({(time.perf_counter() - t0) / 60:.1f} min)\n", flush=True)
