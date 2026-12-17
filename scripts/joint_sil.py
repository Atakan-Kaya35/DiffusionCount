"""One silhouette Δφ for several shapes (instead of one per shape, as in spec_multi.py on black/<shape>).

Same recipe as spec_multi --routed --pairemb --k 6 --blend 0.85: per shape, up to K references per
count from that shape's black pool; Δφ distils slerp(ε, nearest ref, 0.85). The shape reaches Δφ
only through the pooled prompt embedding c̄ ("... black crosses" vs "... black triangles") plus a
route embedding per (shape, n, k). Evaluation writes stage-1 latents into
runs/specmain/black_<shape>/armcache/<tag>[v]_latents.pt for twostage_eval.py --l1.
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
T = list(range(1, 11)); SEEDS = 8; EVAL_SEED = 24680; POOL_SEED = 13579; BL = 0.85; K = 6
ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="cross,triangle"); ap.add_argument("--steps", type=int, default=24000)
ap.add_argument("--tag", default="joint"); ap.add_argument("--pool", type=int, default=128)
args = ap.parse_args(); SH = args.shapes.split(",")


def slerp_b(a, b, t):
    af, bf = a.flatten(1).float(), b.flatten(1).float()
    an, bn = af / af.norm(dim=1, keepdim=True), bf / bf.norm(dim=1, keepdim=True)
    om = torch.acos((an * bn).sum(1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)); s = torch.sin(om)
    return ((torch.sin((1 - t) * om) / s) * af + (torch.sin(t * om) / s) * bf).view_as(a)


def lowfreq(x):
    v = F.avg_pool2d(x.float(), 8).flatten(1); return v / v.norm(dim=1, keepdim=True)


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

# per-shape reference tables, stacked: index [shape, n-1, k]
P, R, V, CB = {}, [], [], []
for sh in SH:
    prow = [r for r in json.load(open(f"{OUT}/black_{sh}/pool.json"))["rows"] if r["i"] < args.pool]
    P[sh] = {n: ps.prompt(n, "black", sh)[0] for n in T}
    rt, vt = [], []
    for n in T:
        cand = sorted([r for r in prow if r["n"] == n], key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n), r["i"]))
        good = [r["i"] for r in cand if abs(r["owl"] - n) + abs(r["col"] - n) <= 2.0][:K] or [cand[0]["i"]]
        rt.append(torch.stack([pool[good[min(j, len(good) - 1)]] for j in range(K)])); vt.append([j < len(good) for j in range(K)])
    R.append(torch.stack(rt)); V.append(vt)
    CB.append(torch.stack([gen.encode_prompts([P[sh][n]]).pooled[0].float() for n in T]))
    print(f"  {sh} refs per n: " + " ".join(str(sum(v)) for v in vt), flush=True)
R = torch.stack(R).to(dev)                       # (S,10,K,c,h,w)
Rlf = lowfreq(R.flatten(0, 2)).view(len(SH), len(T), K, -1)
V = torch.tensor(V, device=dev); CB = torch.stack(CB).to(dev); NN = torch.tensor(T, device=dev)

net = build_sampler(scfg, c, CB.shape[-1]).to(dev)
net.route = torch.nn.Embedding(len(SH) * len(T) * K, int(scfg.get("cond_dim", 256))).to(dev)
_cond = net.condition
net.condition = lambda n, cb, _c=_cond: _c(n, cb) + net.route(net._k)


def nearest(e, si, j):
    sim = (Rlf[si, j] * lowfreq(e)[:, None, :]).sum(-1).masked_fill(~V[si, j], -9)
    return sim


def run(e, si, j, k):
    net._k = (si * len(T) + j) * K + k
    return net(e, NN[j], CB[si, j])


f = f"{OUT}/sampler_{args.tag}_{'_'.join(SH)}.pt"
if os.path.exists(f):
    net.load_state_dict(torch.load(f))
else:
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps); g = torch.Generator().manual_seed(7); t0 = time.perf_counter()
    for step in range(args.steps):
        si = torch.randint(0, len(SH), (16,), generator=g).to(dev); j = torch.randint(0, len(T), (16,), generator=g).to(dev)
        e = torch.randn(16, c, h, w, generator=g).to(dev)
        with torch.no_grad():
            k = nearest(e, si, j).argmax(1); tg = slerp_b(e, R[si, j, k], BL)
        loss = F.mse_loss(run(e, si, j, k), tg)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if (step + 1) % 4000 == 0:
            print(f"  step {step + 1}: mse {loss.item():.4f} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    torch.save(net.state_dict(), f)
net.eval()

for s_i, sh in enumerate(SH):
    d = f"{OUT}/black_{sh}/armcache"; os.makedirs(d, exist_ok=True)
    for arm in [args.tag, args.tag + "v"]:
        if os.path.exists(f"{d}/{arm}_latents.pt"):
            print(f"  black/{sh} {arm}: cached", flush=True); continue
        rows, lats = [], {}
        for s in range(SEEDS):
            for n in T:
                e = eps_ev[s:s + 1].to(dev); si = torch.tensor([s_i], device=dev); j = torch.tensor([n - 1], device=dev)
                with torch.no_grad():
                    sim = nearest(e, si, j)[0]
                    order = [int(k) for k in sim.argsort(descending=True) if V[s_i, n - 1, k]]
                    best = None
                    for k in (order if arm.endswith("v") else order[:1]):
                        lat = gen.generate_latents(run(e, si, j, torch.tensor([k], device=dev)), gen.encode_prompts([P[sh][n]]))
                        im = to_uint8_images(gen.decode(lat))[0]; cc = float(col.count(im, "black", sh).count)
                        if best is None or abs(cc - n) < best[0]:
                            best = (abs(cc - n), lat, im, cc)
                        if cc == n:
                            break
                lats[(s, n)] = best[1][0].half().cpu()
                rows.append(dict(seed=s, target=n, col=best[3], owl=float(count_images(owl, [best[2]], "black", sh)[0].count)))
        torch.save(lats, f"{d}/{arm}_latents.pt"); json.dump(rows, open(f"{d}/{arm}.json", "w"))
        print(f"  black/{sh} {arm}: MAE owl {np.mean([abs(r['owl'] - r['target']) for r in rows]):.2f}"
              f"  col {np.mean([abs(r['col'] - r['target']) for r in rows]):.2f}"
              f"  exact {np.mean([r['owl'] == r['target'] for r in rows]):.2f}", flush=True)
