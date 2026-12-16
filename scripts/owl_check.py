"""Blind by-eye check of the OWLv2 count, and offline re-tuning of its instance selection.

OWLv2 is both the training signal and the only counter, so its errors never show up in our numbers. This
script measures them against human counts:

  make     generate prompt-only and sampler images (same seeds / n), save each image, OWLv2's raw detections
           (every box logit + box, so the selection rules can be re-tuned without the GPU), a hidden key, and a
           blind counting page (index.html: shuffled, no prompt, no n, no source shown)
  page     rebuild index.html only
  analyse  OWLv2 vs the human counts (by n and by source; does the sampler's gain hold by human count?),
           then a grid search over the selection settings (threshold, NMS, nesting, group boxes, min area),
           tuned on even seeds and reported on odd seeds

    python scripts/owl_check.py make --ckpt runs/m_overfit_8seeds_apple_seed1_sdxl/sampler_step000300.pt \\
        --seeds 100 101 102 103 104 105 106 107 --counts 3 7 9 10 --out runs/owl_check_2026-12-13
    python scripts/owl_check.py analyse --out runs/owl_check_2026-12-13 --human path/to/human_counts.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import torch
from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.novel.losses.owl_count import OwlParams, hard_count


# ------------------------------------------------------------------------------------------------ make
@torch.no_grad()
def make(args) -> None:
    import numpy as np
    from PIL import Image

    from countsampler.data.prompts import build_prompt_sampler
    from countsampler.generator import FrozenTurboGenerator
    from countsampler.novel.losses.owl_count import OwlCountCritic
    from countsampler.training import load_sampler_checkpoint
    from countsampler.utils.config import wrap
    from countsampler.utils.misc import resolve_device

    sampler, ckpt = load_sampler_checkpoint(args.ckpt)
    cfg = wrap(ckpt["config"])
    device = resolve_device(cfg.experiment.get("device", "auto"))
    gen = FrozenTurboGenerator.from_config(cfg.generator, device)
    sampler = sampler.to(device).eval()
    owl = OwlCountCritic(device=device, gradient_checkpointing=False)
    prompter = build_prompt_sampler(cfg.data)
    out = Path(args.out)
    (out / "imgs").mkdir(parents=True, exist_ok=True)

    cases = [(s, n, src) for s in args.seeds for n in args.counts for src in ("prompt", "sampler")]
    ids = list(range(1, len(cases) + 1))
    random.Random(args.shuffle_seed).shuffle(ids)                # the page shows images in id order
    key, dets = [], {}
    for (seed, n, src), iid in zip(cases, ids):
        eps = torch.randn(1, *gen.latent_shape, generator=torch.Generator().manual_seed(seed)).to(device)
        prompt = prompter.prompt(n, "", args.object)[0]
        enc = gen.encode_prompts([prompt])
        z = eps if src == "prompt" else sampler(eps, torch.tensor([n], device=device))
        img = gen.decode(gen.generate_latents(z, enc))
        logits, boxes = owl.detect(img, [args.object])
        owl_n = int(owl.count_loss(img, [args.object], torch.zeros(1, dtype=torch.long))["hard"][0])
        assert hard_count(logits[0].cpu(), boxes[0].cpu(), owl.p) == owl_n     # offline count = critic count
        arr = ((img[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(np.ascontiguousarray(arr)).save(out / "imgs" / f"{iid:03d}.png")
        dets[iid] = {"logits": logits[0].cpu().half(), "boxes": boxes[0].cpu().half()}
        key.append({"id": iid, "seed": seed, "n": n, "source": src, "prompt": prompt, "owl": owl_n})
        print(f"{iid:03d}  seed {seed} n={n:2d} {src:7s} OWLv2 {owl_n}", flush=True)
    key.sort(key=lambda r: r["id"])
    meta = {"ckpt": str(args.ckpt), "object": args.object, "owl_params": owl.p.__dict__, "images": key}
    (out / "key_DO_NOT_OPEN.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    torch.save(dets, out / "detections.pt")
    write_page(out, [r["id"] for r in key])
    print(f"\nopen {(out / 'index.html').resolve()}")


# ------------------------------------------------------------------------------------------------ page
PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Blind apple count</title>
<style>
  :root { color-scheme: light dark; --fg: #1d1d1f; --muted: #6e6e73; --line: #d2d2d7; --bg: #fbfbfd; --accent: #0a66c2; }
  @media (prefers-color-scheme: dark) { :root { --fg: #f5f5f7; --muted: #a1a1a6; --line: #3a3a3c; --bg: #161617; --accent: #4ea1ff; } }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg); background: var(--bg); }
  main { max-width: 1100px; margin: 0 auto; padding: 20px; display: grid; grid-template-columns: minmax(0, 1fr) 300px; gap: 24px; }
  h1 { font-size: 18px; margin: 0 0 4px; }
  .muted { color: var(--muted); }
  .stage { position: relative; }
  .stage img { width: 100%; max-height: 82vh; object-fit: contain; border: 1px solid var(--line); border-radius: 6px; cursor: zoom-in; background: #000; }
  .stage img.zoom { max-height: none; cursor: zoom-out; }
  .panel { display: flex; flex-direction: column; gap: 14px; }
  label.big { font-weight: 600; }
  input[type=number] { width: 100%; font-size: 28px; padding: 6px 10px; border: 1px solid var(--line); border-radius: 6px; background: transparent; color: var(--fg); }
  .row { display: flex; gap: 8px; }
  button { flex: 1; font: inherit; padding: 8px 10px; border-radius: 6px; border: 1px solid var(--line); background: transparent; color: var(--fg); cursor: pointer; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .check { display: flex; gap: 8px; align-items: flex-start; }
  .bar { height: 6px; background: var(--line); border-radius: 3px; overflow: hidden; }
  .bar > div { height: 100%; background: var(--accent); width: 0; }
  .dots { display: flex; flex-wrap: wrap; gap: 3px; }
  .dots span { width: 14px; height: 14px; border-radius: 3px; border: 1px solid var(--line); cursor: pointer; }
  .dots span.done { background: var(--accent); border-color: var(--accent); }
  .dots span.cur { outline: 2px solid var(--fg); outline-offset: 1px; }
  details { border-top: 1px solid var(--line); padding-top: 10px; }
</style></head>
<body><main>
  <section>
    <h1>Blind apple count <span class="muted" id="pos"></span></h1>
    <p class="muted" style="margin:0 0 10px">Click the image to zoom. Type the count, press Enter for the next image.</p>
    <div class="stage"><img id="img" alt="image to count"></div>
  </section>
  <aside class="panel">
    <div>
      <label class="big" for="count">How many apples?</label>
      <input id="count" type="number" min="0" max="200" inputmode="numeric" autocomplete="off">
    </div>
    <label class="check"><input type="checkbox" id="unsure"> <span>Unsure about this count</span></label>
    <label class="check"><input type="checkbox" id="extras"> <span>There are apple-like things I did <b>not</b> count (painted patterns, background blobs, unclear shapes)</span></label>
    <div class="row"><button id="prev">&larr; Back</button><button id="next" class="primary">Save &amp; next &rarr;</button></div>
    <div class="bar"><div id="bar"></div></div>
    <div class="muted" id="progress"></div>
    <div class="dots" id="dots" aria-label="jump to image"></div>
    <button id="download" class="primary">Download counts (human_counts.json)</button>
    <details open><summary><b>Counting rule</b></summary>
      <p>Count every real apple you can see, including apples that are partly hidden or cut off by the image edge.</p>
      <p>Do not count painted patterns, background texture or shapes you cannot tell are apples. If there are any, tick the second box.</p>
      <p class="muted">You will not see the prompt, the intended number or which method made the image. That is on purpose. Answers are saved in this browser as you go.</p>
    </details>
  </aside>
</main>
<script>
const IDS = __IDS__;
const KEY = "owl_check___SHEET__";
const st = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = Math.max(0, IDS.findIndex(id => !(id in st))); if (IDS.every(id => id in st)) i = 0;
const $ = s => document.getElementById(s);
const pad = n => String(n).padStart(3, "0");
IDS.forEach((id, k) => { const d = document.createElement("span"); d.title = "image " + (k + 1); d.onclick = () => { save(); show(k); }; $("dots").appendChild(d); });
function show(k) {
  i = k; const id = IDS[i], r = st[id] || {};
  $("img").src = "imgs/" + pad(id) + ".png"; $("img").classList.remove("zoom");
  $("count").value = (r.count === undefined ? "" : r.count); $("unsure").checked = !!r.unsure; $("extras").checked = !!r.extras;
  $("pos").textContent = "· image " + (i + 1) + " of " + IDS.length;
  const done = IDS.filter(x => x in st).length;
  $("progress").textContent = done + " of " + IDS.length + " counted";
  $("bar").style.width = (100 * done / IDS.length) + "%";
  [...$("dots").children].forEach((d, k2) => { d.className = (IDS[k2] in st ? "done" : "") + (k2 === i ? " cur" : ""); });
  $("count").focus();
}
function save() {
  const v = $("count").value.trim(); if (v === "") return false;
  st[IDS[i]] = { count: parseInt(v, 10), unsure: $("unsure").checked, extras: $("extras").checked, t: Date.now() };
  localStorage.setItem(KEY, JSON.stringify(st)); return true;
}
$("next").onclick = () => { if (!save()) { $("count").focus(); return; } show(Math.min(i + 1, IDS.length - 1)); };
$("prev").onclick = () => { save(); show(Math.max(i - 1, 0)); };
$("count").addEventListener("keydown", e => { if (e.key === "Enter") $("next").click(); });
$("img").onclick = () => $("img").classList.toggle("zoom");
$("download").onclick = () => {
  save();
  const out = { sheet: "__SHEET__", ratings: IDS.filter(id => id in st).map(id => Object.assign({ id: id }, st[id])) };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: "application/json" }));
  a.download = "human_counts.json"; a.click();
};
show(i);
</script></body></html>
"""


def write_page(out: Path, ids: list[int]) -> None:
    html = PAGE.replace("__IDS__", json.dumps(ids)).replace("__SHEET__", out.name)
    (out / "index.html").write_text(html, encoding="utf-8")


# ------------------------------------------------------------------------------------------------ analyse
def _table(rows, key_fn, value_fns, title):
    groups: dict = {}
    for r in rows:
        groups.setdefault(key_fn(r), []).append(r)
    print(f"\n{title}")
    for k in sorted(groups):
        g = groups[k]
        print(f"  {str(k):>16s}  " + "  ".join(f"{name} {fn(g)}" for name, fn in value_fns))


def analyse(args) -> None:
    out = Path(args.out)
    meta = json.loads((out / "key_DO_NOT_OPEN.json").read_text(encoding="utf-8"))
    dets = torch.load(out / "detections.pt", weights_only=True)
    human = {r["id"]: r for r in json.loads(Path(args.human).read_text(encoding="utf-8"))["ratings"]}
    rows = [{**k, "human": human[k["id"]]["count"], "unsure": human[k["id"]].get("unsure", False),
             "extras": human[k["id"]].get("extras", False)} for k in meta["images"] if k["id"] in human]
    print(f"{len(rows)} of {len(meta['images'])} images counted; unsure {sum(r['unsure'] for r in rows)}, "
          f"apple-like extras {sum(r['extras'] for r in rows)}")

    def mae(a, b):
        return lambda g: f"{sum(abs(r[a] - r[b]) for r in g) / len(g):5.2f}"

    def bias(g):
        return f"{sum(r['owl'] - r['human'] for r in g) / len(g):+5.2f}"

    def agree(g):
        return f"{sum(r['owl'] == r['human'] for r in g)}/{len(g)}"

    cols = [("|OWL-human|", mae("owl", "human")), ("OWL-human", bias), ("OWL==human", agree)]
    _table(rows, lambda r: "all", cols, "1. Is OWLv2's count right? (against your count)")
    _table(rows, lambda r: r["n"], cols, "   by the prompt's n")
    _table(rows, lambda r: r["source"], cols, "   by source")
    _table(rows, lambda r: f"extras={r['extras']}", cols, "   images with uncounted apple-like things")
    print("\n   biggest disagreements:")
    for r in sorted(rows, key=lambda r: -abs(r["owl"] - r["human"]))[:8]:
        print(f"    img {r['id']:03d}  seed {r['seed']} n={r['n']:2d} {r['source']:7s} OWL {r['owl']:3d}  you {r['human']:3d}"
              + ("  (unsure)" if r["unsure"] else "") + ("  (extras)" if r["extras"] else ""))

    def exact(c):
        return lambda g: f"{sum(r[c] == r['n'] for r in g)}/{len(g)}"

    def err(c):
        return lambda g: f"{sum(abs(r[c] - r['n']) for r in g) / len(g):5.2f}"

    _table(rows, lambda r: r["source"], [("exact(OWL)", exact("owl")), ("exact(you)", exact("human")),
                                         ("err(OWL)", err("owl")), ("err(you)", err("human"))],
           "2. Does the sampler's gain hold by YOUR count? (exact = count equals the prompt's n)")
    _table(rows, lambda r: (r["n"], r["source"]), [("err(OWL)", err("owl")), ("err(you)", err("human"))],
           "   by n and source")

    # 3. re-tune the selection on even seeds, report on odd seeds (and all); unsure images left out of tuning
    base = OwlParams(**{k: v for k, v in meta["owl_params"].items() if k in OwlParams.__dataclass_fields__})
    grid = {"threshold": [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4], "nms_iou": [0.3, 0.4, 0.5, 0.6, 0.7],
            "contain": [0.6, 0.7, 0.8, 0.9], "group_min": [2, 3, 4, 999], "min_area": [0.0, 0.0025, 0.005, 0.01]}
    tune = [r for r in rows if r["seed"] % 2 == 0 and not r["unsure"]]
    test = [r for r in rows if r["seed"] % 2 == 1]

    def score(p, rs):
        return sum(abs(hard_count(dets[r["id"]]["logits"], dets[r["id"]]["boxes"], p) - r["human"]) for r in rs) / max(1, len(rs))

    print(f"\n3. Re-tuning OWLv2's instance selection ({len(tune)} tuning images = even seeds, "
          f"{len(test)} test images = odd seeds)")
    results = []
    names = list(grid)
    for vals in itertools.product(*grid.values()):
        p = OwlParams(**{**base.__dict__, **dict(zip(names, vals))})
        results.append((score(p, tune), vals, p))
    results.sort(key=lambda x: x[0])
    print(f"   current settings: tune |OWL-human| {score(base, tune):.2f}, test {score(base, test):.2f}, "
          f"all {score(base, rows):.2f}   ({', '.join(f'{k}={getattr(base, k)}' for k in names)})")
    for s, vals, p in results[:5]:
        print(f"   tuned:            tune {s:.2f}, test {score(p, test):.2f}, all {score(p, rows):.2f}   "
              f"({', '.join(f'{k}={v}' for k, v in zip(names, vals))})")
    best = results[0][2]
    (out / "tuned_owl_params.json").write_text(json.dumps({k: getattr(best, k) for k in names}, indent=1),
                                               encoding="utf-8")
    print(f"\n   best settings written to {out / 'tuned_owl_params.json'} (not applied anywhere)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--ckpt", required=True)
    m.add_argument("--object", default="apple")
    m.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 108)))
    m.add_argument("--counts", type=int, nargs="+", default=[3, 7, 9, 10])
    m.add_argument("--shuffle_seed", type=int, default=0)
    m.add_argument("--out", default="runs/owl_check")
    pg = sub.add_parser("page")
    pg.add_argument("--out", default="runs/owl_check")
    a = sub.add_parser("analyse")
    a.add_argument("--out", default="runs/owl_check")
    a.add_argument("--human", required=True, help="human_counts.json downloaded from index.html")
    args = ap.parse_args()
    if args.cmd == "make":
        make(args)
    elif args.cmd == "page":
        meta = json.loads((Path(args.out) / "key_DO_NOT_OPEN.json").read_text(encoding="utf-8"))
        write_page(Path(args.out), [r["id"] for r in meta["images"]])
    else:
        analyse(args)


if __name__ == "__main__":
    main()
