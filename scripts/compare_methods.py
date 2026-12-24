"""Re-run published count-correction methods on Method M's CoCoCount protocol.

Same prompts, starting noise (seeds 0-3), generator weights (SDXL-Turbo, 512 px, bf16) and YOLOv9e counter as
docs/results/bench on the method-m-owl-sampler branch, so every row pairs image by image with Method M's records.

    python scripts/compare_methods.py encode                               # text encodings (once)
    python scripts/compare_methods.py bon  --out runs/compare/bon          # best-of-N seeds, OWLv2 picks
    python scripts/compare_methods.py d2d  --out runs/compare/d2d --seeds 0
    python scripts/compare_methods.py reno --out runs/compare/reno --seeds 0
    python scripts/compare_methods.py score --out runs/compare/bon         # YOLOv9 counts of every saved image

The method never sees YOLOv9: `score` runs afterwards on the saved PNGs. Runs resume (finished images are skipped).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from countsampler.generator.turbo import FrozenTurboGenerator, vae_decode  # noqa: E402
from countsampler.utils.misc import to_uint8_images  # noqa: E402

MODELS = {"sdxl": "stabilityai/sdxl-turbo", "sd": "stabilityai/sd-turbo"}
REF = ROOT / "report/data/cococount_baseline_yolo.csv"
DEV = ROOT / "benchmarks/d2d_style_small.jsonl"
PAPER = ROOT / "benchmarks/paper_figures.jsonl"  # prompts shown in the compared papers' figures
WORK = ROOT / "runs/compare"
YOLO = ROOT / "runs/compare/yolov9e.pt"
DEVICE = torch.device("cuda")


# ------------------------------------------------------------------ prompts, generator
def load_items(which: str) -> list[dict]:
    if which == "cococount":
        rows = {}
        for r in csv.DictReader(open(REF, encoding="utf-8")):
            rows[int(r["item"])] = {"item": int(r["item"]), "prompt": r["prompt"], "object": r["object"],
                                    "target": int(r["target"])}
        return [rows[i] for i in sorted(rows)]
    out = []  # "small": all D2D-style Small prompts; "dev": every 16th of them, used to tune D2D
    for i, line in enumerate(open(PAPER if which == "paper" else DEV, encoding="utf-8")):
        d = json.loads(line)
        o = d["objects"][0] if "objects" in d else {"name": d["object"], "count": d["count"]}
        out.append({"item": i, "prompt": d["prompt"], "object": o["name"], "target": o["count"]})
    return out[::16] if which == "dev" else out


@torch.no_grad()
def cmd_encode(a):
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    mid, xl = MODELS[a.model], a.model == "sdxl"
    kw = {"variant": "fp16", "dtype": torch.bfloat16}
    toks = [CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer")]
    tes = [CLIPTextModel.from_pretrained(mid, subfolder="text_encoder", **kw).to(DEVICE).eval()]
    if xl:
        toks.append(CLIPTokenizer.from_pretrained(mid, subfolder="tokenizer_2"))
        tes.append(CLIPTextModelWithProjection.from_pretrained(mid, subfolder="text_encoder_2", **kw)
                   .to(DEVICE).eval())
    cache = {}
    for p in sorted({it["prompt"] for w in ("cococount", "dev", "paper", "small") for it in load_items(w)}):
        hidden = []
        for tok, te in zip(toks, tes):
            ids = tok([p], padding="max_length", max_length=tok.model_max_length, truncation=True,
                      return_tensors="pt").input_ids.to(DEVICE)
            out = te(ids, output_hidden_states=xl)
            hidden.append(out.hidden_states[-2] if xl else out[0])
        pooled = out[0] if xl else out.pooler_output
        cache[p] = (torch.cat(hidden, -1)[0].cpu(), pooled[0].cpu())
    WORK.mkdir(parents=True, exist_ok=True)
    torch.save(cache, WORK / f"{a.model}_text.pt")
    print(f"{len(cache)} prompts encoded")


def load_generator(model: str) -> FrozenTurboGenerator:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

    mid = MODELS[model]
    kw = {"variant": "fp16", "torch_dtype": torch.bfloat16}
    unet = UNet2DConditionModel.from_pretrained(mid, subfolder="unet", **kw)
    vae = AutoencoderKL.from_pretrained(mid, subfolder="vae", **kw)
    sched = DDPMScheduler.from_pretrained(mid, subfolder="scheduler")
    gen = FrozenTurboGenerator(unet=unet, vae=vae, text_encoders=[], tokenizers=[],
                               alphas_cumprod=sched.alphas_cumprod,
                               prediction_type=sched.config.get("prediction_type", "epsilon"), family=model,
                               device=DEVICE, dtype=torch.bfloat16, resolution=512)
    gen._prompt_cache = {k: (h.to(DEVICE), p.to(DEVICE)) for k, (h, p) in torch.load(WORK / f"{model}_text.pt").items()}
    # checkpointing needs train(); neither network has dropout or batch norm, so outputs do not change
    gen.unet.train()
    gen.vae.enable_gradient_checkpointing()
    gen.vae.train()
    for block in gen.vae.decoder.up_blocks:  # diffusers checkpoints whole blocks; per layer saves another 0.6 GB
        for layer in [*block.resnets, *(block.upsamplers or [])]:
            layer.forward = checkpointed(layer.forward)
    return gen


def checkpointed(f):
    return lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k) if torch.is_grad_enabled() else f(*a, **k)


def start_noise(gen, seed: int) -> torch.Tensor:
    """Identical to run_benchmark_evaluation: the noise depends on the seed only."""
    return torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(DEVICE)


@torch.no_grad()
def render(gen, z, enc, steps):
    return gen.decode(gen.generate_latents(z, enc, steps))


def staged_grad(gen, z, enc, steps, loss_fn):
    """d loss(image) / d z in three stages (critic, decoder, U-Net) whose graphs never coexist, to fit 8 GB.
    loss_fn(image) returns (loss or None to stop, info)."""
    with torch.no_grad():
        lat = gen.unroll(z, enc, steps)[-1].x0_hat
        img = vae_decode(gen.vae, lat, grad=True)
    img = img.requires_grad_(True)
    loss, info = loss_fn(img)
    if loss is None:
        return None, img.detach(), info
    g_img, = torch.autograd.grad(loss, img)
    del loss
    return backprop_image_grad(gen, z, lat, enc, steps, g_img), img.detach(), info


def backprop_image_grad(gen, z, lat, enc, steps, g_img):
    """Pull an image gradient back through the decoder, then through the U-Net (one extra forward each)."""
    lat = lat.detach().requires_grad_(True)
    g_lat, = torch.autograd.grad(vae_decode(gen.vae, lat, grad=True), lat, g_img)
    z = z.detach().requires_grad_(True)
    return torch.autograd.grad(gen.unroll(z, enc, steps)[-1].x0_hat, z, g_lat)[0]


class Run:
    """One folder per method: images/<item>_s<seed>[_tag].png and records.jsonl. Resumable."""

    def __init__(self, out):
        self.dir = Path(out)
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "records.jsonl"
        self.rows = [json.loads(x) for x in open(self.path, encoding="utf-8")] if self.path.exists() else []
        self.done = {(r["item"], r["seed"]) for r in self.rows}

    def jobs(self, items, seeds, sample=None):
        """CoCoCount repeats prompts (200 items, 161 distinct); with shared seeds the repeats are the same image,
        so each distinct prompt is run once. summarize_comparison.py weights them back to 200."""
        first = {}
        for it in items:
            first.setdefault(it["prompt"], it)
        todo = list(first.values())
        if sample:  # fixed random order, so that any finished prefix is an unbiased sample of the benchmark
            np.random.default_rng(0).shuffle(todo)
            todo = todo[:sample]
        return [(it, s) for s in seeds for it in todo if (it["item"], s) not in self.done]

    def save(self, img, it, seed, tag=""):
        name = f"{it['item']:04d}_s{seed}{tag}.png"
        Image.fromarray(to_uint8_images(img)[0]).save(self.dir / "images" / name, compress_level=1)
        return name

    def add(self, row):
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def parse_steps(s):
    return [int(x) for x in s.split(",")]


# ------------------------------------------------------------------ best-of-N seed selection
def cmd_bon(a):
    from countsampler.evaluation.hard_counters import OwlV2Counter

    gen, run, owl = load_generator(a.model), Run(a.out), OwlV2Counter()
    steps = parse_steps(a.steps)
    for it, s in run.jobs(load_items(a.items)[:a.limit], a.seeds, a.sample):
        enc = gen.encode_prompts([it["prompt"]])
        cand = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(a.n):  # candidate 0 is the prompt-alone image; stop at the first exact OWLv2 count
            z = start_noise(gen, s if k == 0 else 10_000 + 1000 * s + k)
            img = render(gen, z, enc, steps)
            c = owl.count(to_uint8_images(img)[0], None, it["object"]).count
            cand.append({"k": k, "owl": c, "t": time.perf_counter() - t0, "file": run.save(img, it, s, f"_k{k}")})
            if c == it["target"]:
                break
        run.add({**it, "seed": s, "cands": cand})


# ------------------------------------------------------------------ OWLv2 critic with gradient
class OwlCritic:
    """All OWLv2 box logits for one class, differentiable in the image ([-1, 1], square)."""

    def __init__(self):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        mid = "google/owlv2-base-patch16-ensemble"
        self.proc = Owlv2Processor.from_pretrained(mid)
        self.model = Owlv2ForObjectDetection.from_pretrained(mid, dtype=torch.bfloat16).to(DEVICE).eval()
        self.model.requires_grad_(False)
        self.model.gradient_checkpointing_enable()
        self.model.train()  # needed for checkpointing; dropout is 0 in this model
        ip = self.proc.image_processor
        self.mean = torch.tensor(ip.image_mean, device=DEVICE).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=DEVICE).view(1, 3, 1, 1)
        self.size = ip.size["height"]
        self.text = {}

    def __call__(self, img, obj):
        if obj not in self.text:
            self.text[obj] = self.proc(text=[[f"a photo of a {obj}"]], return_tensors="pt").to(DEVICE)
        x = F.interpolate((img.clamp(-1, 1) + 1) / 2, size=(self.size, self.size), mode="bilinear",
                          align_corners=False, antialias=True)
        out = self.model(pixel_values=((x - self.mean) / self.std).to(torch.bfloat16), **self.text[obj])
        return out.logits.float()[0, :, 0]


# ------------------------------------------------------------------ D2D (Yoo et al., arXiv 2510.19278)
def nll_reg(x):
    """L'_reg = |x|^2 / 2 - (d - 1) log |x|"""
    r = x.float().norm()
    return 0.5 * r ** 2 - (x.numel() - 1) * torch.log(r)


def make_lmn(d):
    return torch.nn.Sequential(torch.nn.Linear(d, 100), torch.nn.ReLU(), torch.nn.Linear(100, 100),
                               torch.nn.ReLU(), torch.nn.Linear(100, d)).to(DEVICE)


def mix(lmn, x, w=0.2):
    return w * x + (1 - w) * lmn(x.flatten()[None]).view_as(x)


def aligned_lmn(d, path):
    """Algorithm 2: align the LMN output with the Gaussian shell, once per base model."""
    torch.manual_seed(1)
    lmn = make_lmn(d)
    if path.exists():
        lmn.load_state_dict(torch.load(path))
        return lmn
    opt = torch.optim.Adam(lmn.parameters(), lr=1e-4)
    for _ in range(100):
        x = torch.randn(d, device=DEVICE)
        for _ in range(200):
            opt.zero_grad()
            (0.01 * nll_reg(mix(lmn, x))).backward()
            opt.step()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(lmn.state_dict(), path)
    return lmn


def cmd_d2d(a):
    """Our implementation from the paper (no code is public). Published settings: LMN 100-100, w=0.2, tau=0.2,
    beta=300, alpha=5, lr 5e-4, K=200, calibration >= 70 steps at lr 1e-3 until 0.01 L'_reg <= -712.8, early stop
    at f = N. Not published, so chosen on dev prompts: optimiser, clip value, and the regulariser's a, c
    (we use the paper's L'_reg variant, its Table 26). We return the best iterate, not the last."""
    gen, run, owl = load_generator(a.model), Run(a.out), OwlCritic()
    steps, d = parse_steps(a.steps), int(np.prod(gen.latent_shape))
    base = aligned_lmn(d, ROOT / "runs/compare/lmn_aligned.pt").state_dict()
    base = {k: v.clone() for k, v in base.items()}
    beta, tz = 300.0, float(np.log(0.2 / 0.8))
    for it, s in run.jobs(load_items(a.items)[:a.limit], a.seeds, a.sample):
        enc, n = gen.encode_prompts([it["prompt"]]), it["target"]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lmn = make_lmn(d)
        lmn.load_state_dict(base)
        x = start_noise(gen, s)
        opt = torch.optim.Adam(lmn.parameters(), lr=1e-3)
        for i in range(400):  # stage 1: calibration (the paper resamples x on failure; ours must keep the seed)
            loss = 0.01 * nll_reg(mix(lmn, x))
            if i >= 70 and loss.item() <= -712.8:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        params = list(lmn.parameters())
        opt = (torch.optim.SGD(params, lr=a.lr, momentum=0.9) if a.optim == "sgd"
               else torch.optim.Adam(params, lr=a.lr))
        best, trace = None, []

        def critic(img):
            z = owl(img, it["object"])
            f = torch.sigmoid(beta * (z - tz)).sum()
            c = int(round(f.item()))
            if c == n:
                return None, c
            sign = 1.0 if f.item() > n else -1.0
            return (torch.sigmoid(beta * sign * (z - tz)) * sign * (z - tz)).sum(), c

        for i in range(a.iters):  # stage 2: numeracy
            xp = mix(lmn, x)
            g, img, c = staged_grad(gen, xp, enc, steps, critic)
            trace.append(c)
            if best is None or abs(c - n) < abs(best[0] - n):
                best = (c, img, i)
            if g is None:
                break
            near = min(1.0, abs(c - n) / 3)  # smaller steps close to the target, as the paper describes
            for grp in opt.param_groups:
                grp["lr"] = a.lr * max(near, 1 / 3)
            opt.zero_grad()
            (5.0 * (xp * g.detach()).sum() + 0.01 * nll_reg(xp)).backward()
            torch.nn.utils.clip_grad_norm_(params, a.clip)
            opt.step()
        run.add({**it, "seed": s, "critic": best[0], "best_iter": best[2], "iters": len(trace), "trace": trace,
                 "t": time.perf_counter() - t0, "norm": xp.norm().item(), "file": run.save(best[1], it, s)})


# ------------------------------------------------------------------ ReNO (Eyring et al., NeurIPS 2024)
def cmd_reno(a):
    """Official settings: SGD on the noise, lr 5, Nesterov momentum 0.9, 50 iterations, grad clip 0.1, norm
    regulariser 0.01, and the image with the lowest reward loss is kept. CLIP term left out (see rewards.py)."""
    from countsampler.evaluation.rewards import RenoRewards

    gen, run, rew, steps = load_generator(a.model), Run(a.out), RenoRewards(), parse_steps(a.steps)
    for it, s in run.jobs(load_items(a.items)[:a.limit], a.seeds, a.sample):
        enc = gen.encode_prompts([it["prompt"]])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        z = torch.nn.Parameter(start_noise(gen, s))
        opt = torch.optim.SGD([z], lr=5.0, momentum=0.9, nesterov=True)
        best, trace = None, []
        for i in range(a.iters):
            with torch.no_grad():
                lat = gen.unroll(z, enc, steps)[-1].x0_hat
                raw = vae_decode(gen.vae, lat, grad=True)
                img = raw.clamp(-1, 1)
            last = i == a.iters - 1
            total, g_img, parts = rew.loss_and_grad((img + 1) / 2, it["prompt"], grad=not last)
            trace.append(round(total, 4))
            if best is None or total < best[0]:
                best = (total, img, i, parts)
            if last:
                break
            opt.zero_grad()
            g_raw = g_img / 2 * (raw.abs() <= 1)  # d((clamp(raw) + 1) / 2) / d raw
            z.grad = backprop_image_grad(gen, z, lat, enc, steps, g_raw)
            (0.01 * nll_reg(z)).backward()
            torch.nn.utils.clip_grad_norm_([z], 0.1)
            opt.step()
        run.add({**it, "seed": s, "best_iter": best[2], "rewards": best[3], "loss0": trace[0], "loss": best[0],
                 "t": time.perf_counter() - t0, "norm": z.norm().item(), "file": run.save(best[1], it, s)})


# ------------------------------------------------------------------ prompt alone (parity check, 1-step row)
def cmd_base(a):
    gen, run, steps = load_generator(a.model), Run(a.out), parse_steps(a.steps)
    for it, s in run.jobs(load_items(a.items)[:a.limit], a.seeds, a.sample):
        t0 = time.perf_counter()
        img = render(gen, start_noise(gen, s), gen.encode_prompts([it["prompt"]]), steps)
        torch.cuda.synchronize()
        run.add({**it, "seed": s, "t": time.perf_counter() - t0, "file": run.save(img, it, s)})


# ------------------------------------------------------------------ Method M (sampler code lives on its own branch)
def cmd_method_m(a):
    """--code: a checkout of the method-m-owl-sampler branch, which also holds the checkpoint."""
    from countsampler.evaluation.hard_counters import OwlV2Counter

    gen, run, owl, steps = load_generator(a.model), Run(a.out), OwlV2Counter(), parse_steps(a.steps)
    for m in [m for m in sys.modules if m.split(".")[0] == "countsampler"]:
        del sys.modules[m]
    sys.path.insert(0, a.code)
    from countsampler.training import load_sampler_checkpoint

    sampler, _ = load_sampler_checkpoint(Path(a.code) / "runs/m_long_rmsprop_sdxl/sampler_step001208.pt", DEVICE)
    for it, s in run.jobs(load_items(a.items)[:a.limit], a.seeds, a.sample):
        enc = gen.encode_prompts([it["prompt"]])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            z = sampler(start_noise(gen, s), torch.tensor([it["target"]], device=DEVICE), enc.pooled.float())
        img = render(gen, z, enc, steps)
        torch.cuda.synchronize()
        t = time.perf_counter() - t0
        run.add({**it, "seed": s, "t": t, "critic": owl.count(to_uint8_images(img)[0], None, it["object"]).count,
                 "file": run.save(img, it, s)})


# ------------------------------------------------------------------ YOLOv9 scoring
def cmd_score(a):
    from ultralytics import YOLO as Y

    out = Path(a.out)
    path = out / "yolo.json"
    counts = json.loads(path.read_text()) if path.exists() else {}
    model = Y(str(YOLO))
    todo = []
    for r in Run(out).rows:
        for f in ([c["file"] for c in r["cands"]] if "cands" in r else [r["file"]]):
            if f not in counts:
                todo.append((f, r["object"]))
    for f, obj in todo:
        img = np.asarray(Image.open(out / "images" / f))
        res = model.predict(img[..., ::-1].copy(), conf=0.25, device=0, verbose=False)[0]
        counts[f] = sum(res.names[int(c)] == obj for c in res.boxes.cls.tolist())
    path.write_text(json.dumps(counts))
    print(f"scored {len(todo)} new images, {len(counts)} in total")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["encode", "base", "bon", "d2d", "reno", "method_m", "score"])
    ap.add_argument("--out")
    ap.add_argument("--model", default="sdxl", choices=list(MODELS))
    ap.add_argument("--items", default="cococount", choices=["cococount", "dev", "paper", "small"])
    ap.add_argument("--limit", type=int, help="first K items (smoke tests)")
    ap.add_argument("--sample", type=int, help="K distinct prompts in a fixed random order")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--steps", default="999,499", help="denoising timesteps; 999 = one step")
    ap.add_argument("--n", type=int, default=16, help="bon: most candidates per image")
    ap.add_argument("--iters", type=int, default=200, help="d2d 200, reno 50")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--optim", default="sgd", choices=["sgd", "adam"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--code", help="method_m: checkout of the method-m-owl-sampler branch")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
