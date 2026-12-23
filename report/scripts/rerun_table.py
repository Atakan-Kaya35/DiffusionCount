"""D2D and ReNO re-runs against our methods on the same CoCoCount images (80 random distinct prompts, seed 0).

    python report/scripts/rerun_table.py runs/compare/sdxl_bon runs/compare/sdxl_d2d runs/compare/sdxl_reno
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distinct_stats import DATA, best_of, paired, table  # noqa: E402


def single(folder):
    yolo = json.loads((folder / "yolo.json").read_text())
    recs = [json.loads(x) for x in open(folder / "records.jsonl", encoding="utf-8")]
    return {(r["prompt"], r["seed"]): (yolo[r["file"]], r["target"], r["object"]) for r in recs if r["file"] in yolo}, recs


def main(bon, *others):
    rng, runs = np.random.default_rng(0), {}
    for f in map(Path, others):
        runs[f.name], recs = single(f)
        t = [r["t"] for r in recs]
        print(f"{f.name}: {len(recs)} images, median {np.median(t):.0f} s, mean {np.mean(t):.0f} s")
    keys = sorted(set.intersection(*(set(d) for d in runs.values())))
    rows = {"prompt": table(DATA / "cococount_baseline_yolo.csv"), "method_m": table(DATA / "cococount_sampler_yolo.csv"),
            **{f"check{n}": best_of(Path(bon), n) for n in (4, 16)}, **runs}
    rows = {k: {q: d[q] for q in keys} for k, d in rows.items()}
    boot, out = rng.integers(len(keys), size=(4000, len(keys))), {}
    for k, d in rows.items():
        e = np.array([d[q][0] - d[q][1] for q in keys])
        ci = [np.percentile(v[boot].mean(1), [2.5, 97.5]).tolist() for v in (100.0 * (e == 0), np.abs(e))]
        out[k] = {"n": len(e), "exact": 100 * np.mean(e == 0), "exact_ci": ci[0], "mae": np.abs(e).mean(),
                  "mae_ci": ci[1], "bias": e.mean(), "vs": {o: paired(rows[o], d) for o in rows if o != k}}
        print(f"{k:12s} n={len(e)} exact {out[k]['exact']:.1f} [{ci[0][0]:.1f}, {ci[0][1]:.1f}]  MAE {out[k]['mae']:.2f} "
              f"[{ci[1][0]:.2f}, {ci[1][1]:.2f}]  bias {e.mean():+.2f}")
    for k in runs:
        for o in ("prompt", "method_m", "check4", "check16"):
            v = out[k]["vs"][o]
            print(f"  {k} vs {o}: fixed {v['fixed']} broken {v['broken']} p={v['p_exact']:.2g}, error p={v['p_error']:.2g}")
    (DATA / "rerun_table.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(*sys.argv[1:])
