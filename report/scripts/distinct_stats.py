"""CoCoCount statistics on distinct images only.

    python report/scripts/distinct_stats.py --records <docs/results/bench as csv files> --bon runs/compare/sdxl_bon

CoCoCount lists 200 prompts but only 161 are distinct, and with a shared starting noise a repeated prompt gives the
same image. Every number here uses each (prompt, seed) once. Intervals resample prompts (4 images per prompt).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

DATA = Path(__file__).resolve().parents[1] / "data"
TRAIN = {"apple", "car", "cat", "dog", "bird"}


def table(path):
    """{(prompt, seed): (count, target, object)}"""
    return {(r["prompt"], int(r["seed"])): (int(r["counted"]), int(r["target"]), r["object"])
            for r in csv.DictReader(open(path, encoding="utf-8"))}


def best_of(folder, n, owl=False):
    yolo, out = json.loads((folder / "yolo.json").read_text()), {}
    for r in map(json.loads, open(folder / "records.jsonl", encoding="utf-8")):
        c = min(r["cands"][:n], key=lambda x: (abs(x["owl"] - r["target"]), x["k"]))
        out[(r["prompt"], r["seed"])] = (c["owl"] if owl else yolo[c["file"]], r["target"], r["object"])
    return out


def describe(d, rng):
    keys = sorted(d)
    e = np.array([d[k][0] - d[k][1] for k in keys])
    t = np.array([d[k][1] for k in keys])
    new = np.array([d[k][2] not in TRAIN for k in keys])
    prompts = np.array([k[0] for k in keys])
    seeds = np.array([k[1] for k in keys])
    by = [np.flatnonzero(prompts == p) for p in np.unique(prompts)]
    boot = []
    for _ in range(4000):
        i = np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))])
        boot.append((100 * np.mean(e[i] == 0), np.abs(e[i]).mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    ex = [100 * np.mean(e[seeds == s] == 0) for s in np.unique(seeds)]
    return {"n": len(e), "exact": 100 * np.mean(e == 0), "std": np.std(ex), "exact_ci": [lo[0], hi[0]],
            "mae": np.abs(e).mean(), "mae_ci": [lo[1], hi[1]], "bias": e.mean(), "mae7": np.abs(e[t >= 7]).mean(),
            "within1": 100 * np.mean(np.abs(e) <= 1), "over": 100 * np.mean(e > 0), "under": 100 * np.mean(e < 0),
            "exact_unseen": 100 * np.mean(e[new] == 0), "n_unseen": int(new.sum()), "mae_unseen": np.abs(e[new]).mean(),
            "mae_by_n": {int(v): np.abs(e[t == v]).mean() for v in np.unique(t)}}


def paired(a, b):
    keys = sorted(set(a) & set(b))
    ea, eb = (np.array([abs(d[k][0] - d[k][1]) for k in keys]) for d in (a, b))
    f, g = int(((ea > 0) & (eb == 0)).sum()), int(((ea == 0) & (eb > 0)).sum())
    return {"n": len(keys), "fixed": f, "broken": g, "p_exact": binomtest(f, f + g).pvalue,
            "p_error": wilcoxon(ea, eb).pvalue}


def select_over_seeds(yolo, owl, n, rng):
    """Count check applied to n of a prompt's 4 recorded seeds (picked by OWLv2, scored by YOLOv9), all subsets."""
    from itertools import combinations
    out = {}
    for p in {k[0] for k in yolo}:
        res = []
        for c in combinations(range(4), n):
            s = min(c, key=lambda s: (abs(owl[(p, s)][0] - owl[(p, s)][1]), s))
            res.append(abs(yolo[(p, s)][0] - yolo[(p, s)][1]))
        out[p] = (np.mean([r == 0 for r in res]) * 100, np.mean(res))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--bon", type=Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    T = {f"{r}_{c}": table(a.records / f"cococount_{r}_{c}.csv") for r in ("baseline", "sampler")
         for c in ("yolo", "owlv2")}
    B = {n: best_of(a.bon, n) for n in (1, 2, 4, 8, 16)}
    out = {"rows": {"prompt": describe(T["baseline_yolo"], rng), "method_m": describe(T["sampler_yolo"], rng),
                    **{f"check{n}": describe(B[n], rng) for n in B}},
           "tests": {"m_vs_prompt": paired(T["baseline_yolo"], T["sampler_yolo"]),
                     "m_vs_prompt_owl": paired(T["baseline_owlv2"], T["sampler_owlv2"]),
                     **{f"check{n}_vs_prompt": paired(T["baseline_yolo"], B[n]) for n in B},
                     **{f"check{n}_vs_m": paired(T["sampler_yolo"], B[n]) for n in B}},
           "owl": {k: describe(T[f"{k}_owlv2"], rng)["exact"] for k in ("baseline", "sampler")}, "m_plus_check": {}}
    for n in (1, 2, 3, 4):
        p = select_over_seeds(T["baseline_yolo"], T["baseline_owlv2"], n, rng)
        m = select_over_seeds(T["sampler_yolo"], T["sampler_owlv2"], n, rng)
        P, M = (np.array([d[k] for k in sorted(p)]) for d in (p, m))
        i = rng.integers(len(P), size=(4000, len(P)))
        ci = np.percentile((M - P)[i].mean(1), [2.5, 97.5], axis=0)
        out["m_plus_check"][n] = {"prompt": P.mean(0).tolist(), "method_m": M.mean(0).tolist(),
                                  "diff_exact_ci": ci[:, 0].tolist(), "diff_mae_ci": ci[:, 1].tolist()}
    (DATA / "distinct_stats.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out["rows"].items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if a != "mae_by_n"},
              {n: round(x, 2) for n, x in v["mae_by_n"].items()})
    for k in ("tests", "owl", "m_plus_check"):
        for a_, b in out[k].items():
            print(k, a_, b)


if __name__ == "__main__":
    main()
