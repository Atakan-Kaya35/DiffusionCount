"""Diversity recovery for the spec main setup: several references per count, nearest one wins.

spec_main.py pulls every seed 85% of the way to ONE reference noise r_n, so all seeds at target n
look alike (diversity ~0.39 of baseline). Here each n gets up to K references: the pool noises
whose images both counters read closest to n (score |owl-n|+|col-n| <= MAXSCORE). A seed ε is
pulled toward the reference whose LOW-FREQUENCY layout (8x8 average-pooled latent) is most similar
to its own. Different seeds land on different references, so layouts differ, while each target is
still a noise demonstrably rendered as n. The low-frequency rule also makes the assignment smooth
enough for Δφ to learn.

Arms (same held-out bank and prompts as spec_main.py, true number in the prompt):
  sel<b>    no network: slerp(ε, nearest ref, b) directly - the ceiling Δφ distills
  multi<b>  Δφ distilled to that target

Reuses runs/specmain/<cell>/pool.json; writes eval_multi.json and thumbs_multi.npz there.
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
ap.add_argument("--cells", default="all"); ap.add_argument("--k", type=int, default=4)
ap.add_argument("--maxscore", type=float, default=2.0); ap.add_argument("--blend", type=float, default=0.85)
ap.add_argument("--pool", type=int, default=48); ap.add_argument("--tag", default="")
ap.add_argument("--steps", type=int, default=4000)
ap.add_argument("--quality", action="store_true", help="prefer clean references: pool_quality.json CLIP minus border penalty")
ap.add_argument("--exact", action="store_true", help="oracle bank: refs = every pool noise with owl == n and |col - n| <= 1 (up to --k); falls back to --maxscore")
ap.add_argument("--selonly", action="store_true", help="evaluate only the no-network arms (prompt, sel); no training")
ap.add_argument("--outtag", default="", help="name for output files (default: tag)")
ap.add_argument("--clipeval", action="store_true", help="CLIP-score every eval image and also render the prompt-only arm")
ap.add_argument("--pairemb", action="store_true", help="route embedding per (count, reference) pair instead of per reference slot")
ap.add_argument("--routed", action="store_true", help="feed the nearest-reference index to Δφ as a learned embedding")
ap.add_argument("--verify", action="store_true", help="extra arm: try every reference route, keep the first whose stage-1 colour count equals n")
ap.add_argument("--vpasses", type=int, default=1, help="count-check passes over the routes; pass p>0 jitters ε by slerp(ε, fresh, 0.3)")
ap.add_argument("--strict", action="store_true", help="count check also rejects silhouettes with border-touching parts or fragments < 0.35x the median part")
ap.add_argument("--topo", type=float, default=0.0, help="weight of the β₀ persistence loss; fine-tunes --topo_from instead of training from scratch")
ap.add_argument("--topo_from", default="k6rp_s12k", help="tag of the distilled sampler to fine-tune with --topo")
ap.add_argument("--topo_lf", type=int, default=0, help="if >0, project the β₀ gradient on z onto its avg-pool(k) low-frequency part")
ap.add_argument("--topo_lr", type=float, default=5e-5)
ap.add_argument("--topo_steps", type=int, default=600); ap.add_argument("--topo_bs", type=int, default=2)
args = ap.parse_args(); STEPS = args.steps
cells = CELLS if args.cells == "all" else [tuple(x.split("/")) for x in args.cells.split(",")]
BL = args.blend; TAG = args.tag or (f"k{args.k}" + ("r" if args.routed else ""))


def slerp_b(a, b, t):
    af, bf = a.flatten(1).float(), b.flatten(1).float()
    an, bn = af / af.norm(dim=1, keepdim=True), bf / bf.norm(dim=1, keepdim=True)
    om = torch.acos((an * bn).sum(1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7)); s = torch.sin(om)
    return ((torch.sin((1 - t) * om) / s) * af + (torch.sin(t * om) / s) * bf).view_as(a)


def lowfreq(x):  # (B,c,64,64) -> unit vectors of the 8x8 pooled layout
    v = F.avg_pool2d(x.float(), 8).flatten(1); return v / v.norm(dim=1, keepdim=True)


FLAT = 'data.templates=["a flat lay photo of {count} {color} {shape} on a white background"]'
cfg = load_config([f"{WT}/configs/base.yaml", f"{WT}/configs/gpu_8gb.yaml"],
                  [FLAT, "data.include_count=true", "data.n_max=10", "generator.batch_chunk=1"])
seed_everything(int(cfg.experiment.seed)); dev = resolve_device(cfg.experiment.get("device", "auto"))
gen = FrozenTurboGenerator.from_config(cfg.generator, dev)
owl = build_hard_counter("owlv2", device=gen.device, threshold=0.1, query_color=False)
col = build_hard_counter("color"); ps = PromptSampler(cfg.data); c, h, w = gen.latent_shape
if args.clipeval:
    from countsampler.evaluation.metrics import ClipScorer
    clip = ClipScorer(device=dev)
pool = torch.randn(args.pool, c, h, w, generator=torch.Generator().manual_seed(POOL_SEED))
eps_ev = torch.randn(SEEDS, c, h, w, generator=torch.Generator().manual_seed(EVAL_SEED))
scfg = dict(cfg.sampler); scfg["norm_preserve"] = True

def topo_finetune(net, run, target, P, d, f, NN):
    """Fine-tune a distilled Δφ with the β₀ persistence loss on the generated silhouette mask.
    The mask is read off the x̂0 latent through a linear latent->brightness map fitted on decoded
    pool renders (differentiable, no VAE backprop). The distillation MSE stays as an anchor."""
    from countsampler.generator.turbo import PromptEncoding
    from countsampler.novel.losses.persistence import betti0_loss, hard_betti0
    net.load_state_dict(torch.load(f"{d}/sampler_{args.topo_from}_bl{int(BL * 100)}.pt"))
    encs = {n: gen.encode_prompts([P[n]]) for n in T}
    X, Y = [], []
    with torch.no_grad():  # fit brightness ≈ a·latent + b on 20 pool renders, at 64x64
        for i in range(20):
            n = T[i % len(T)]; lat = gen.generate_latents(pool[i:i + 1].to(dev), encs[n])
            br = F.avg_pool2d(((gen.decode(lat) + 1) / 2).mean(1, keepdim=True).float(), 8)
            X.append(torch.cat([lat.float(), torch.ones_like(lat[:, :1])], 1).flatten(2)[0].T); Y.append(br.flatten())
    X, Y = torch.cat(X).float(), torch.cat(Y).float(); coef = torch.linalg.lstsq(X, Y[:, None]).solution
    print(f"  latent->brightness fit R^2 {1 - ((X @ coef)[:, 0] - Y).var() / Y.var():.3f}", flush=True)

    def mask(lat):  # soft "black object" mask, (B,64,64)
        br = torch.einsum("bchw,c->bhw", torch.cat([lat.float(), torch.ones_like(lat[:, :1])], 1), coef[:, 0])
        return torch.sigmoid((110 / 255 - br) / 0.05)
    if args.topo_steps == 0:  # diagnostic: proxy error of the untouched sampler, eval vs train mode
        g = torch.Generator().manual_seed(11)
        for mode in ["eval", "train"]:
            getattr(net, mode)(); errs = []
            with torch.no_grad():
                for _ in range(20):
                    j = torch.randint(0, len(T), (2,), generator=g).to(dev); e = torch.randn(2, c, h, w, generator=g).to(dev)
                    z = run(e, j); jb = [T[int(k)] for k in j]
                    enc = PromptEncoding(torch.cat([encs[n].hidden for n in jb]), torch.cat([encs[n].pooled for n in jb]))
                    mk = mask(gen.unroll(z, enc)[-1].x0_hat)
                    errs += [abs(hard_betti0(m_) - n_) for m_, n_ in zip(mk, jb)]
            print(f"  diag {mode}: |b0-n| {np.mean(errs):.2f}", flush=True)
        sys.exit(0)
    opt = torch.optim.AdamW(net.parameters(), lr=args.topo_lr); g = torch.Generator().manual_seed(11)
    net.train(); hist = []; t0 = time.perf_counter()
    for step in range(args.topo_steps):
        j = torch.randint(0, len(T), (16,), generator=g).to(dev); e = torch.randn(16, c, h, w, generator=g).to(dev)
        with torch.no_grad():
            tg, _ = target(e, j)
        z = run(e, j); loss_mse = F.mse_loss(z, tg)
        B = args.topo_bs; jb = [T[int(k)] for k in j[:B]]
        enc = PromptEncoding(torch.cat([encs[n].hidden for n in jb]), torch.cat([encs[n].pooled for n in jb]))
        zb = z[:B]
        if args.topo_lf > 0:  # only the layout-scale part of the β₀ gradient reaches Δφ
            zb = zb + 0 * zb; zb.register_hook(lambda gr: F.interpolate(F.avg_pool2d(gr, args.topo_lf), scale_factor=args.topo_lf))
        mk = mask(gen.unroll(zb, enc)[-1].x0_hat); nb = NN[j[:B]]
        loss_topo = betti0_loss(mk, nb)
        loss = loss_mse + args.topo * loss_topo
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        hist.append((loss_mse.item(), loss_topo.item(), np.mean([abs(hard_betti0(m_) - int(n_)) for m_, n_ in zip(mk, nb)])))
        if (step + 1) % 50 == 0:
            a = np.array(hist[-50:]).mean(0)
            print(f"  topo step {step + 1}: mse {a[0]:.4f} topo {a[1]:.3f} |b0-n| {a[2]:.2f}"
                  f" ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    torch.save(net.state_dict(), f)


for color, shape in cells:
    t0 = time.perf_counter(); d = f"{OUT}/{color}_{shape}"
    P = {n: ps.prompt(n, color, shape)[0] for n in T}
    pj = json.load(open(f"{d}/pool.json")); prow = pj["rows"]
    if pj["n_pool"] < args.pool:  # grow: the seeded stream's prefix is unchanged, so render only new indices
        jobs = [(i, n) for n in T for i in range(pj["n_pool"], args.pool)]
        for b in range(0, len(jobs), 8):
            jb = jobs[b:b + 8]
            with torch.no_grad():
                u8 = to_uint8_images(gen.decode(gen.generate_latents(torch.stack([pool[i] for i, _ in jb]).to(dev),
                                                                     gen.encode_prompts([P[n] for _, n in jb]))))
            oc = [float(r.count) for r in count_images(owl, list(u8), color, shape)]
            prow += [dict(i=i, n=n, owl=oc[k], col=float(col.count(u8[k], color, shape).count)) for k, (i, n) in enumerate(jb)]
        json.dump(dict(n_pool=args.pool, rows=prow), open(f"{d}/pool.json", "w"))
        print(f"  {color}/{shape} pool grown to {args.pool} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    prow = [r for r in prow if r["i"] < args.pool]
    # refs[n] = list of pool indices (best first), padded table for batched lookup
    refs = {}
    for n in T:
        cand = sorted([r for r in prow if r["n"] == n], key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n), r["i"]))
        if args.quality:  # within the count tolerance, cleanest first: exact-ish counts (score<=1) before score 2
            qd = {(r["i"], r["n"]): r["clip"] - 50 * r["border"] for r in json.load(open(f"{d}/pool_quality.json"))}
            cand = sorted(cand, key=lambda r: (abs(r["owl"] - n) + abs(r["col"] - n) > 1, -qd[(r["i"], n)]))
        good = [r["i"] for r in cand if args.exact and r["owl"] == n and abs(r["col"] - n) <= 1][:args.k] or \
               [r["i"] for r in cand if abs(r["owl"] - n) + abs(r["col"] - n) <= args.maxscore][:args.k]
        refs[n] = good or [cand[0]["i"]]
    print(f"  {color}/{shape} refs per n: " + " ".join(str(len(refs[n])) for n in T), flush=True)
    K = max(len(v) for v in refs.values())
    Rtab = torch.stack([torch.stack([pool[refs[n][min(j, len(refs[n]) - 1)]] for j in range(K)]) for n in T]).to(dev)  # (10,K,c,h,w)
    Rlf = lowfreq(Rtab.flatten(0, 1)).view(len(T), K, -1)
    valid = torch.tensor([[j < len(refs[n]) for j in range(K)] for n in T], device=dev)
    NN = torch.tensor(T, device=dev)
    cb_all = torch.stack([gen.encode_prompts([P[n]]).pooled[0].float() for n in T])

    def target(e, j):  # e (B,...) on dev, j index into T
        sim = (Rlf[j] * lowfreq(e)[:, None, :]).sum(-1).masked_fill(~valid[j], -9)
        pick = sim.argmax(1)
        return slerp_b(e, Rtab[j, pick], BL), pick

    f = f"{d}/sampler_{TAG}_bl{int(BL * 100)}.pt"; net = build_sampler(scfg, c, cb_all.shape[1]).to(dev)
    if args.routed:
        # k = nearest reference by low-frequency layout: a fixed, parameter-free function of ε.
        # Δφ gets it as an embedding added to its condition, so it need not learn the hard switch.
        net.route = torch.nn.Embedding(K * (len(T) if args.pairemb else 1), int(scfg.get("cond_dim", 256))).to(dev)
        _cond = net.condition
        net.condition = lambda n, cb, _c=_cond: _c(n, cb) + net.route(net._k)
    def run(e, j):
        if args.routed:
            net._k = target(e, j)[1] + (j * K if args.pairemb else 0)
        return net(e, NN[j], cb_all[j])
    if args.selonly:
        pass
    elif args.topo > 0 and not os.path.exists(f):
        topo_finetune(net, run, target, P, d, f, NN)
    elif os.path.exists(f):
        net.load_state_dict(torch.load(f))
    else:
        opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS); g = torch.Generator().manual_seed(7)
        for step in range(STEPS):
            j = torch.randint(0, len(T), (16,), generator=g).to(dev); e = torch.randn(16, c, h, w, generator=g).to(dev)
            with torch.no_grad():
                tg, _ = target(e, j)
            loss = F.mse_loss(run(e, j), tg)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        torch.save(net.state_dict(), f)
    net.eval()

    def verified(e, j, pb, color, shape, P):
        out, picks = [], []
        for i, (s_, n) in enumerate(pb):
            sim = (Rlf[j[i]] * lowfreq(e[i:i + 1])).sum(-1).masked_fill(~valid[j[i]], -9)
            order = [int(k) for k in sim.argsort(descending=True) if valid[j[i], k]]
            best = None; gr = torch.Generator().manual_seed(7000 * s_ + n)
            cands = [(p_, k) for p_ in range(args.vpasses) for k in order]
            for p_, k in cands:
                net._k = torch.tensor([k + (int(j[i]) * K if args.pairemb else 0)], device=dev)
                ei = e[i:i + 1] if p_ == 0 else slerp_b(e[i:i + 1], torch.randn(1, c, h, w, generator=gr).to(dev), 0.3)
                lat = gen.generate_latents(net(ei, NN[j[i:i + 1]], cb_all[j[i:i + 1]]), gen.encode_prompts([P[n]]))
                im = to_uint8_images(gen.decode(lat))[0]
                cc = float(col.count(im, color, shape).count)
                bad = clean_penalty(im) if args.strict else 0
                if best is None or abs(cc - n) + bad < best[0]:
                    best = (abs(cc - n) + bad, lat, k)
                if cc == n and bad == 0:
                    break
            out.append(best[1]); picks.append(best[2])
        return torch.cat(out), torch.tensor(picks)

    def clean_penalty(im):  # 1 per border-touching part or fragment (< 0.35x median part area) in the black silhouette
        from scipy import ndimage
        lab, m = ndimage.label(im.max(-1) < 110)
        if m == 0:
            return 0
        areas = ndimage.sum(np.ones_like(lab), lab, range(1, m + 1)); big = areas[areas >= 64]
        med = np.median(big) if len(big) else 0
        edge = set(np.unique(np.concatenate([lab[:6].ravel(), lab[-6:].ravel(), lab[:, :6].ravel(), lab[:, -6:].ravel()]))) - {0}
        return len(edge) + int(((areas >= 64) & (areas < 0.35 * med)).sum())

    def rejection(e, pb, color, shape, P):
        out, picks = [], []
        for i, (s_, n) in enumerate(pb):
            gr = torch.Generator().manual_seed(1000 * s_ + n); best = None
            for k in range(K):
                z = e[i:i + 1] if k == 0 else torch.randn(1, c, h, w, generator=gr).to(dev)
                lat = gen.generate_latents(z, gen.encode_prompts([P[n]]))
                cc = float(col.count(to_uint8_images(gen.decode(lat))[0], color, shape).count)
                if best is None or abs(cc - n) < best[0]:
                    best = (abs(cc - n), lat, k)
                if cc == n:
                    break
            out.append(best[1]); picks.append(best[2])
        return torch.cat(out), torch.tensor(picks)

    rows, thumbs = [], {}
    pairs = [(s, n) for s in range(SEEDS) for n in T]
    arms = ["prompt", f"sel{int(BL * 100)}"] + ([] if args.selonly else [f"{TAG}_{int(BL * 100)}"])
    vtag = f"{TAG}_{int(BL * 100)}v" + (f"{args.vpasses}" if args.vpasses > 1 else "") + ("s" if args.strict else "")
    for tag in arms + ([vtag, "promptv"] if args.verify else []):
        # arm cache: an arm's images depend only on its key, so render each one once per cell
        key = (tag if tag in ("prompt", "promptv") else
               f"sel{int(BL * 100)}_k{args.k}_p{args.pool}" + ("q" if args.quality else "") + ("x" if args.exact else "") if tag.startswith("sel") else tag)
        cf = f"{d}/armcache/{key}"
        if os.path.exists(cf + ".json"):
            cr = json.load(open(cf + ".json"))
            if not args.clipeval or all(r["clip"] == r["clip"] for r in cr):
                for r in cr: r["arm"] = tag
                rows += cr; thumbs.update({f"{tag}_s{s}": v for s, v in enumerate(np.load(cf + ".npz")["t"])})
                print(f"  {color}/{shape} {tag:>8}: cached ({key})", flush=True); continue
        imgs, picks, lats = {}, {}, {}
        for b in range(0, len(pairs), 8):
            pb = pairs[b:b + 8]; e = torch.stack([eps_ev[s] for s, _ in pb]).to(dev)
            j = torch.tensor([n - 1 for _, n in pb], device=dev)
            with torch.no_grad():
                tg, pk = target(e, j)
                if tag == "promptv":  # ablation: plain rejection sampling, ε then fresh noises, same counter and budget
                    lat, pk = rejection(e, pb, color, shape, P)
                    u8 = to_uint8_images(gen.decode(lat))
                elif tag == vtag:  # count check at sampling: routes in layout-similarity order, first exact count wins
                    lat, pk = verified(e, j, pb, color, shape, P)
                    u8 = to_uint8_images(gen.decode(lat))
                else:
                    z = e if tag == "prompt" else tg if tag.startswith("sel") else run(e, j)
                    lat = gen.generate_latents(z, gen.encode_prompts([P[n] for _, n in pb])); u8 = to_uint8_images(gen.decode(lat))
                for k, p_ in enumerate(pb): lats[p_] = lat[k].half().cpu()
            oc = [float(r.count) for r in count_images(owl, list(u8), color, shape)]
            cs = clip(u8, [f"a {color} {shape}"] * len(pb)) if args.clipeval else [float("nan")] * len(pb)
            for k, (s, n) in enumerate(pb):
                imgs[(s, n)] = u8[k]
                rows.append(dict(color=color, shape=shape, arm=tag, seed=s, target=n, owl=oc[k],
                                 col=float(col.count(u8[k], color, shape).count), ref=int(pk[k]), clip=float(cs[k])))
        div = float(np.mean([np.stack([imgs[(s, n)].astype(np.float32) for s in range(SEEDS)]).std(axis=0).mean() for n in T]))
        for r in rows:
            if r["arm"] == tag: r["div"] = div
        for s in range(3):
            thumbs[f"{tag}_s{s}"] = np.stack([imgs[(s, n)][::2, ::2] for n in T])
        os.makedirs(f"{d}/armcache", exist_ok=True)
        torch.save({p_: v for p_, v in lats.items()}, f"{d}/armcache/{key}_latents.pt")  # stage-1 input for twostage_eval
        json.dump([r for r in rows if r["arm"] == tag], open(cf + ".json", "w"))
        np.savez_compressed(cf + ".npz", t=np.stack([thumbs[f"{tag}_s{s}"] for s in range(3)]))
        sel = [r for r in rows if r["arm"] == tag]
        nref = np.mean([len({r["ref"] for r in sel if r["target"] == n}) for n in T])
        print(f"  {color}/{shape} {tag:>8}: MAE owl {np.mean([abs(r['owl'] - r['target']) for r in sel]):.2f}"
              f"  col {np.mean([abs(r['col'] - r['target']) for r in sel]):.2f}"
              f"  exact {np.mean([r['owl'] == r['target'] for r in sel]):.2f}  div {div:.1f}  refs used/n {nref:.1f}"
              f"  clip {np.mean([r['clip'] for r in sel]):.2f}", flush=True)
    json.dump(rows, open(f"{d}/eval_multi_{args.outtag or TAG}.json", "w"), indent=1)
    np.savez_compressed(f"{d}/thumbs_multi_{args.outtag or TAG}.npz", **thumbs)
    print(f"  {color}/{shape} done ({(time.perf_counter() - t0) / 60:.1f} min)\n", flush=True)
