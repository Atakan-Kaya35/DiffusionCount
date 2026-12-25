"""Every benchmark number of Table I, the subset rows and the seed control, from the raw per-image records.

    python scripts/report_stats.py            # run from the report folder; needs numpy, pandas, scipy

data/<benchmark>_<baseline|sampler>_<yolo|owlv2>.csv are the records.csv files of docs/results/bench on the
branch method-m-owl-sampler. An image of a multi-object prompt has one row per object: it is exact only if every
object is, and its error is the mean over its objects. CoCoCount repeats 39 of its 200 prompts; each distinct prompt
is used once. Intervals: 95% bootstrap over prompts (20,000 resamples, all seeds of a prompt stay together).
"flip" is the p-value of a sign-flip test over prompts (100,000 draws): the four seeds of a prompt are flipped together,
so it does not assume that they are independent. The Holm correction covers the eight YOLOv9 tests on full benchmarks.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

DATA = Path(__file__).resolve().parents[1] / "data"
TRAINED, SELECTION = {"apple", "car", "cat", "dog", "bird"}, {"cup", "sheep"}   # classes that CoCoCount shares
RNG = np.random.default_rng(1)


def images(bench, arm, counter):
    d = pd.read_csv(DATA / f"{bench}_{arm}_{counter}.csv")
    if bench == "cococount":
        d = d[d.item.isin(d.groupby("prompt").item.min())]
    d = d.assign(err=d.counted - d.target, abs=(d.counted - d.target).abs())
    return d.groupby(["item", "seed"]).agg(prompt=("prompt", "first"), object=("object", "first"), n=("target", "first"),
                                           exact=("image_correct", "first"), err=("err", "mean"), abs=("abs", "mean"))


def interval(delta, prompt):
    g = pd.DataFrame({"p": prompt, "d": delta}).groupby("p").d.agg(["sum", "count"]).to_numpy(float)
    s = np.concatenate([g[RNG.integers(0, len(g), (2000, len(g)))].sum(1) for _ in range(10)])
    return np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


def flip_test(delta, prompt, draws=100_000):
    rng = np.random.default_rng(0)                     # its own stream, so the bootstrap intervals stay the same
    _, g = np.unique(prompt, return_inverse=True)
    s = np.bincount(g, weights=delta)
    hits = sum(int((np.abs((rng.integers(0, 2, (5000, len(s)), dtype=np.int8) * 2 - 1) @ s) >= abs(s.sum()) - 1e-9).sum())
               for _ in range(draws // 5000))
    return (hits + 1) / (draws + 1)


def row(name, p, m):
    a, b = p.exact.to_numpy(bool), m.exact.to_numpy(bool)
    fixed, broken = int((~a & b).sum()), int((a & ~b).sum())
    de, da = (b * 1.0 - a) * 100, (m["abs"] - p["abs"]).to_numpy()
    ce, ca = interval(de, p.prompt.to_numpy()), interval(da, p.prompt.to_numpy())
    fe, fa = flip_test(de, p.prompt.to_numpy()), flip_test(da, p.prompt.to_numpy())
    print(f"{name:34s} {p.prompt.nunique():4d} prompts {len(p):5d} img | exact {a.mean() * 100:4.1f} -> {b.mean() * 100:4.1f}"
          f"  {de.mean():+5.1f} [{ce[0]:+5.1f},{ce[1]:+5.1f}] {fixed:3d}/{broken:<3d} p={binomtest(fixed, fixed + broken).pvalue:.2g} flip {fe:.2g}"
          f" | MAE {p['abs'].mean():.2f} -> {m['abs'].mean():.2f}  {da.mean():+.2f} [{ca[0]:+.2f},{ca[1]:+.2f}] p={wilcoxon(da).pvalue:.2g} flip {fa:.2g}"
          f" | bias {p.err.mean():+.2f} -> {m.err.mean():+.2f}")
    return {name.strip() + " exact": fe, name.strip() + " MAE": fa}


def seed_control(bench):
    """Is the edit a correction of this image, or a draw from a shifted distribution? Compare with another seed."""
    p, m = (images(bench, arm, "yolo").err.unstack("seed").to_numpy() for arm in ("baseline", "sampler"))
    for name, test in [("exact", lambda e: e == 0), ("under-counted", lambda e: e < 0), ("over-counted", lambda e: e > 0)]:
        same, other, moved = [], [], []
        for s in range(p.shape[1]):
            k = test(p[:, s])
            same += list(m[k, s])
            other += [e for t in range(p.shape[1]) if t != s for e in p[k, t]]
            moved += [e for t in range(p.shape[1]) if t != s for e in m[k, t]]
        same, other = np.array(same), np.array(other)
        print(f"{bench:10s} prompt alone {name:14s} n={len(same):4d} | Method M, same seed: exact {np.mean(same == 0) * 100:.0f}%"
              f" MAE {np.abs(same).mean():.2f} | prompt alone, another seed: exact {np.mean(other == 0) * 100:.0f}% MAE {np.abs(other).mean():.2f}"
              f" | Method M, another seed: MAE {np.abs(moved).mean():.2f}")


if __name__ == "__main__":
    p, m = images("cococount", "baseline", "yolo"), images("cococount", "sampler", "yolo")
    full = row("CoCoCount, all", p, m)
    for name, q in [("  15 classes not in training", ~p.object.isin(TRAINED)),
                    ("  13 classes never used", ~p.object.isin(TRAINED | SELECTION)),
                    ("  5 training classes", p.object.isin(TRAINED)),
                    ("  n <= 4 (post hoc)", p.n <= 4), ("  n >= 5 (post hoc)", p.n >= 5)]:
        row(name, p[q], m[q])
    row("CoCoCount, all, OWLv2", images("cococount", "baseline", "owlv2"), images("cococount", "sampler", "owlv2"))
    for bench, counter in [("d2d_small", "yolo"), ("d2d_small", "owlv2"), ("d2d_multi", "yolo"), ("d2d_large", "yolo")]:
        q = row(f"{bench}, {counter}", images(bench, "baseline", counter), images(bench, "sampler", counter))
        full.update(q if counter == "yolo" else {})
    worst = 0
    for i, (name, v) in enumerate(sorted(full.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1, v * (len(full) - i)))
        print(f"  Holm over {len(full)} tests: {name:22s} {v:.5f} -> {worst:.4f}")
    c = (m["abs"] - p["abs"]).groupby(p.object).mean()
    print(f"CoCoCount classes with a lower / equal / higher error: {(c < 0).sum()} / {(c == 0).sum()} / {(c > 0).sum()}")
    for arm, d in (("prompt", p), ("Method M", m)):
        print(f"CoCoCount {arm:9s} over {np.mean(d.err > 0) * 100:.1f}%  under {np.mean(d.err < 0) * 100:.1f}%  within 1 {np.mean(d['abs'] <= 1) * 100:.1f}%"
              f"  objects per image: extra {d.err.clip(lower=0).mean():.2f}, missing {(-d.err).clip(lower=0).mean():.2f}")
    t = pd.DataFrame({"exact p": p.groupby("n").exact.mean() * 100, "exact M": m.groupby("n").exact.mean() * 100,
                      "MAE p": p.groupby("n")["abs"].mean(), "MAE M": m.groupby("n")["abs"].mean(),
                      "over p": p.groupby("n").err.apply(lambda e: (e > 0).mean() * 100)})
    print(t.round(2).to_string())
    s, k = images("d2d_small", "baseline", "yolo"), images("d2d_small", "sampler", "yolo")
    print("D2D-Small under-counted %, prompt -> M:", {int(n): (round((s[s.n == n].err < 0).mean() * 100), round((k[k.n == n].err < 0).mean() * 100)) for n in range(1, 11)})
    seed_control("cococount"); seed_control("d2d_small")
