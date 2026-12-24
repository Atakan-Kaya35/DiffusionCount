"""Collect the comparison runs into results/external_comparison (tables and images; no interpretation).

    python scripts/export_comparison.py --collect      # copy raw records from runs/compare first (machine with the runs)
    python scripts/export_comparison.py                # rebuild every CSV from raw/

Tables are described in results/external_comparison/README.md.
"""
import argparse
import csv
import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/compare"
OUT = ROOT / "results/external_comparison"
RAW = OUT / "raw"
NS = (1, 2, 4, 8, 16)
# run folder -> (benchmark, method id); best-of-N folders give one method per N
SINGLE = {"sdxl_base1": ("cococount", "prompt_alone_1step"), "sdxl_d2d": ("cococount", "d2d_reimpl"),
          "sdxl_reno": ("cococount", "reno_no_clip"), "paper_method_m": ("paper_prompts", "method_m"),
          "paper_d2d": ("paper_prompts", "d2d_reimpl"), "paper_reno": ("paper_prompts", "reno_no_clip")}
BEST = {"sdxl_bon": "cococount", "paper_bon": "paper_prompts"}
BENCH = {"baseline": "prompt_alone", "sampler": "method_m"}
METHOD_M_TRAIN = {"apple", "car", "cat", "dog", "bird"}  # CoCoCount classes also used to train Method M
NOT_COCO = {"monkey", "turtle"}  # YOLOv9 has no such class


def lines(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def write(name, rows):
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print(f"{name}: {len(rows)} rows")


def collect(bench):
    for run in [*SINGLE, *BEST]:
        (RAW / run).mkdir(parents=True, exist_ok=True)
        for f in ("records.jsonl", "yolo.json", "owlv2.json"):
            if (RUNS / run / f).exists():
                shutil.copy(RUNS / run / f, RAW / run / f)
    (RAW / "method_m_benchmark").mkdir(exist_ok=True)
    for r in BENCH:
        for c in ("yolo", "owlv2"):
            shutil.copy(Path(bench) / f"cococount_{r}_{c}.csv", RAW / "method_m_benchmark" / f"cococount_{r}_{c}.csv")


def save_images(rows):
    """Seed-0 image of every method for each paper prompt, as JPEG, plus an index."""
    index = []
    for r in rows:
        if r["benchmark"] != "paper_prompts" or r["seed"] != 0:
            continue
        rel = f"{r['item']:02d}_{r['requested']}_{r['object'].replace(' ', '_')}/{r['method']}.jpg"
        src = RUNS / r["source_run"] / "images" / r["image_file"]
        if src.exists():
            (OUT / "images" / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.open(src).convert("RGB").save(OUT / "images" / rel, quality=92)
        index.append({"file": rel, **{k: r[k] for k in ("prompt", "paper_figure", "requested", "method", "seed",
                                                        "yolov9_count", "owlv2_count")}})
    write("images/index.csv", index)


def extra(run, kind):
    p = RAW / run / f"{kind}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def images():
    """One dict per (benchmark, method, prompt, seed)."""
    rows, cands = [], []
    figure = [json.loads(x)["meta"]["figure"] for x in open(ROOT / "benchmarks/paper_figures.jsonl", encoding="utf-8")]

    def add(bench, method, r, yolo, owl, run, **k):
        obj = r["object"]
        rows.append({"benchmark": bench, "method": method, "item": r["item"], "prompt": r["prompt"], "object": obj,
                     "requested": r["target"], "seed": r["seed"], "yolov9_count": "" if obj in NOT_COCO else yolo,
                     "owlv2_count": owl, "d2d_critic_count": k.get("critic", ""), "images_generated": k.get("gen", 1),
                     "iterations": k.get("iters", ""), "seconds": k.get("t", ""), "timing_ok": k.get("ok", ""),
                     "image_file": k.get("file", ""), "source_run": run,
                     "paper_figure": figure[r["item"]] if bench == "paper_prompts" else ""})

    for b, method in BENCH.items():
        t = {c: list(csv.DictReader(open(RAW / f"method_m_benchmark/cococount_{b}_{c}.csv", encoding="utf-8")))
             for c in ("yolo", "owlv2")}
        seen = set()
        for y, o in zip(t["yolo"], t["owlv2"]):
            assert (y["prompt"], y["seed"]) == (o["prompt"], o["seed"])
            if (y["prompt"], y["seed"]) in seen:  # repeated prompt + same seed = the same image
                continue
            seen.add((y["prompt"], y["seed"]))
            add("cococount", method, {"item": int(y["item"]), "prompt": y["prompt"], "object": y["object"],
                                      "target": int(y["target"]), "seed": int(y["seed"])},
                int(y["counted"]), int(o["counted"]), "method_m_benchmark")
    for run, (bench, method) in SINGLE.items():
        if not (RAW / run / "records.jsonl").exists():
            continue
        yolo, owl = extra(run, "yolo"), extra(run, "owlv2")
        recs = [r for r in lines(RAW / run / "records.jsonl") if r["file"] in yolo]
        per = {"d2d_reimpl": lambda r: r["t"] / r["iters"], "reno_no_clip": lambda r: r["t"] / 50}.get(method)
        med = np.median([per(r) for r in recs if r.get("iters", 99) > 20]) if per else None
        for r in recs:
            it = r.get("iters", 50 if method == "reno_no_clip" else "")
            add(bench, method, r, yolo[r["file"]], owl.get(r["file"], r["critic"] if method == "method_m" else ""), run,
                critic=r["critic"] if method == "d2d_reimpl" else "", iters=it,
                t="" if method == "prompt_alone_1step" else r["t"], ok=bool(per(r) < 1.5 * med) if per else "",
                file=r["file"])
    for run, bench in BEST.items():
        yolo = extra(run, "yolo")
        for r in lines(RAW / run / "records.jsonl"):
            for c in r["cands"]:
                cands.append({"benchmark": bench, "item": r["item"], "prompt": r["prompt"], "object": r["object"],
                              "requested": r["target"], "seed": r["seed"], "try": c["k"] + 1,
                              "noise_seed": r["seed"] if c["k"] == 0 else 10_000 + 1000 * r["seed"] + c["k"],
                              "owlv2_count": c["owl"],
                              "yolov9_count": "" if r["object"] in NOT_COCO else yolo[c["file"]],
                              "seconds_cumulative": c["t"], "image_file": c["file"]})
            for n in NS:
                tried = r["cands"][:n]
                c = min(tried, key=lambda x: (abs(x["owl"] - r["target"]), x["k"]))
                add(bench, f"best_of_{n}", r, yolo[c["file"]], c["owl"], run, gen=len(tried), t=tried[-1]["t"], ok=True,
                    file=c["file"])
    return rows, cands


def subsets(rows):
    """(subset id, {method: {(prompt, seed): row}}), only methods that cover the whole subset."""
    by = {}
    for r in rows:
        if r["yolov9_count"] != "":
            by.setdefault(r["benchmark"], {}).setdefault(r["method"], {})[(r["prompt"], r["seed"])] = r
    coco, paper = by["cococount"], by["paper_prompts"]
    full = set(coco["best_of_1"])
    small = set(coco["d2d_reimpl"]) & set(coco["reno_no_clip"])
    new = {k for k in full if coco["best_of_1"][k]["object"] not in METHOD_M_TRAIN}
    p4, p1 = set(paper["best_of_1"]), {k for k in paper["best_of_1"] if k[1] == 0}
    for name, group, keys in (("cococount_161x4", coco, full), ("cococount_80x1", coco, small),
                              ("cococount_unseen_by_method_m", coco, new), ("paper_prompts_30x4", paper, p4),
                              ("paper_prompts_30x1", paper, p1)):
        yield name, {m: {k: d[k] for k in sorted(keys)} for m, d in sorted(group.items()) if keys <= set(d)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", metavar="BENCH_CSV_DIR", help="docs/results/bench of the Method M branch, flat CSVs")
    a = ap.parse_args()
    if a.collect:
        collect(a.collect)
    rows, cands = images()
    write("per_image.csv", rows)
    write("best_of_n_tries.csv", cands)
    if a.collect:
        save_images(rows)
    summary, by_count, pairs = [], [], []
    for name, methods in subsets(rows):
        err = {m: np.array([r["yolov9_count"] - r["requested"] for r in d.values()]) for m, d in methods.items()}
        first = next(iter(methods.values()))
        req, seeds = np.array([r["requested"] for r in first.values()]), np.array([k[1] for k in first])
        prompts = np.array([k[0] for k in first])
        groups = [np.flatnonzero(prompts == p) for p in np.unique(prompts)]
        rng = np.random.default_rng(0)
        boot = [np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))]) for _ in range(4000)]
        for m, e in err.items():
            ci = np.percentile([(100 * np.mean(e[i] == 0), np.abs(e[i]).mean()) for i in boot], [2.5, 97.5], axis=0)
            t = [r["seconds"] for r in methods[m].values() if r["seconds"] != "" and r["timing_ok"] is True]
            summary.append({"subset": name, "method": m, "images": len(e), "prompts": len(groups),
                            "seeds": len(set(seeds)), "exact_pct": 100 * np.mean(e == 0), "exact_ci95_low": ci[0, 0],
                            "exact_ci95_high": ci[1, 0],
                            "exact_std_over_seeds": float(np.std([100 * np.mean(e[seeds == s] == 0)
                                                                  for s in set(seeds)])),
                            "mae": np.abs(e).mean(), "mae_ci95_low": ci[0, 1], "mae_ci95_high": ci[1, 1],
                            "bias": e.mean(), "within_1_pct": 100 * np.mean(np.abs(e) <= 1),
                            "over_pct": 100 * np.mean(e > 0), "under_pct": 100 * np.mean(e < 0),
                            "mean_images_generated": np.mean([r["images_generated"] for r in methods[m].values()]),
                            "mean_seconds": float(np.mean(t)) if t else "", "images_timed": len(t)})
            for n in np.unique(req):
                s = e[req == n]
                by_count.append({"subset": name, "method": m, "requested": int(n), "images": len(s),
                                 "exact_pct": 100 * np.mean(s == 0), "mae": np.abs(s).mean(), "bias": s.mean()})
        for x, y in combinations(err, 2):
            ex, ey = np.abs(err[x]), np.abs(err[y])
            i, j = int(((ex == 0) & (ey > 0)).sum()), int(((ex > 0) & (ey == 0)).sum())
            pairs.append({"subset": name, "method_a": x, "method_b": y, "images": len(ex), "only_a_exact": i,
                          "only_b_exact": j, "p_exact_sign_test": float(binomtest(i, i + j).pvalue) if i + j else 1.0,
                          "mae_a": ex.mean(), "mae_b": ey.mean(),
                          "p_abs_error_wilcoxon": float(wilcoxon(ex, ey).pvalue) if (ex != ey).any() else 1.0})
    write("summary.csv", summary)
    write("by_requested_count.csv", by_count)
    write("pairwise_tests.csv", pairs)


if __name__ == "__main__":
    main()
