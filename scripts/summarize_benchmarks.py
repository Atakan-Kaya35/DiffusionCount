"""Summarise a benchmark sweep (scripts/run_benchmarks.sh) into one markdown table per counter.

For every benchmark: prompt alone (baseline) vs the sampler, with
  exact     image exact accuracy, mean ± std over seeds (strict: every object right)
  MAE       mean |counted − requested| per object, and the signed bias (counted − requested)
  by count  MAE for requested counts 1–3 / 4–6 / 7–10 / 11–20
  seen      exact accuracy on classes the sampler was trained on vs classes it never saw (--train-objects;
            default: the read from the checkpoint config next to the sweep, data.objects)
  CLIP      CLIP score (only in the pass that computed it)

    python scripts/summarize_benchmarks.py runs/bench [--train-objects apple dog ...] [--out runs/bench/summary.md]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BUCKETS = [(1, 3), (4, 6), (7, 10), (11, 20)]


def load(dirpath: Path):
    m = json.loads((dirpath / "metrics.json").read_text())
    with open(dirpath / "records.csv", newline="") as fh:
        recs = list(csv.DictReader(fh))
    for r in recs:
        r["target"], r["counted"] = int(r["target"]), int(r["counted"])
        r["image_correct"] = r["image_correct"] == "True"
    return m, recs


def image_rows(recs):
    """One entry per (item, seed): correct flag and the set of object names."""
    imgs = {}
    for r in recs:
        k = (r["item"], r["seed"])
        e = imgs.setdefault(k, {"correct": r["image_correct"], "objects": set(), "seed": r["seed"]})
        e["objects"].add(r["object"])
    return list(imgs.values())


def summarize(m, recs, train_objects: set[str]) -> dict:
    err = np.array([r["counted"] - r["target"] for r in recs], dtype=float)
    out = {"exact": m["image_exact_acc_mean_over_seeds"], "exact_std": m["image_exact_acc_std_over_seeds"],
           "mae": float(np.abs(err).mean()), "bias": float(err.mean()),
           "over": float((err > 0).mean()), "under": float((err < 0).mean()), "clip": m.get("clip_score")}
    for lo, hi in BUCKETS:
        e = [abs(r["counted"] - r["target"]) for r in recs if lo <= r["target"] <= hi]
        out[f"mae_{lo}_{hi}"] = float(np.mean(e)) if e else None
    imgs = image_rows(recs)
    seen = [i["correct"] for i in imgs if i["objects"] <= train_objects]
    unseen = [i["correct"] for i in imgs if not (i["objects"] & train_objects)]
    out["exact_seen"], out["n_seen"] = (float(np.mean(seen)) if seen else None), len(seen)
    out["exact_unseen"], out["n_unseen"] = (float(np.mean(unseen)) if unseen else None), len(unseen)
    out["n_images"] = len(imgs)
    return out


def fmt(x, pct=False, sign=False):
    if x is None:
        return "–"
    if pct:
        return f"{100 * x:.1f}"
    return f"{x:+.2f}" if sign else f"{x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="sweep directory (runs/bench)")
    ap.add_argument("--train-objects", nargs="*", default=None)
    ap.add_argument("--ckpt-config", default="runs/m_long_rmsprop_sdxl/config.yaml",
                    help="config of the evaluated checkpoint (for data.objects) when --train-objects is not given")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.train_objects is None:
        import yaml

        cfg = yaml.safe_load(Path(args.ckpt_config).read_text())
        train_objects = set(cfg["data"]["objects"])
    else:
        train_objects = set(args.train_objects)

    root = Path(args.sweep)
    res = defaultdict(dict)                       # (bench, counter) -> row -> summary
    for d in sorted(root.iterdir()):
        if not (d / "metrics.json").exists():
            continue
        bench, row, counter = d.name.rsplit("_", 2)
        res[(bench, counter)][row] = summarize(*load(d), train_objects)

    lines = [f"Sampler trained on: {', '.join(sorted(train_objects))}. 'Seen' = images whose objects are all among "
             "these; 'unseen' = none of them. Exact accuracy in %, mean ± std over seeds.", ""]
    for counter in sorted({c for _, c in res}):
        lines += [f"### Counter: {counter}", "",
                  "| Benchmark | Row | Exact % | MAE | Bias | Over % | MAE n1–3 | n4–6 | n7–10 | n11–20 "
                  "| Exact seen % | Exact unseen % | CLIP |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for (bench, c), rows in sorted(res.items()):
            if c != counter:
                continue
            for row in ("baseline", "sampler"):
                s = rows.get(row)
                if not s:
                    continue
                lines.append(
                    f"| {bench} | {'prompt alone' if row == 'baseline' else 'Method M'} "
                    f"| {fmt(s['exact'], pct=True)} ± {fmt(s['exact_std'], pct=True)} | {fmt(s['mae'])} "
                    f"| {fmt(s['bias'], sign=True)} | {fmt(s['over'], pct=True)} | "
                    + " | ".join(fmt(s[f'mae_{lo}_{hi}']) for lo, hi in BUCKETS)
                    + f" | {fmt(s['exact_seen'], pct=True)} (n={s['n_seen']}) "
                    f"| {fmt(s['exact_unseen'], pct=True)} (n={s['n_unseen']}) | {fmt(s['clip'])} |")
        lines.append("")
    report = "\n".join(lines)
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
        (Path(args.out).with_suffix(".json")).write_text(
            json.dumps({f"{b}|{c}": rows for (b, c), rows in res.items()}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
