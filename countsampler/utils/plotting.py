"""Training curves from a run's log.jsonl -> <run>/curves.png (small multiples, one y-axis per panel).

    from countsampler.utils.plotting import plot_run_curves
    plot_run_curves("runs/m_overfit_apples_n5_sdxl")

Panels are drawn only for keys present in the log, so it works for Methods A, B, C and M.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# Reference categorical palette (fixed order, never cycled), text and grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8a8a8a"

# (title, [(key, label)], y-scale)
PANELS = [
    ("Loss", [("loss/total", "total"), ("loss/cnt", "cnt"), ("loss/anc_low", "anc_low"), ("loss/gap", "gap"),
              ("loss/den", "den"), ("loss/act", "act"), ("loss/rep", "rep"), ("loss/supp", "supp")], "linear"),
    ("Count", [("M/k_hard", "exact MIC count"), ("M/k_soft", "soft MIC count"), ("A/k_hat_mean", "A: soft count")],
     "linear"),
    ("Count error |count − n|", [("M/err_hard", "exact"), ("M/err_soft", "soft"), ("A/k_hat_abs_err", "A"),
                                 ("B/count_abs_err", "B")], "linear"),
    ("Exact-count rate", [("M/exact_hard", "exact MIC count = n"), ("B/count_exact", "B: counter = n"),
                          ("C/frac_peaks_ge_n", "C: ≥ n peaks")], "linear"),
    ("Noise: distance from the seed", [("geom/d_low_mean", "small noise, mean"), ("geom/d_low_max", "small noise, max"),
                                       ("geom/d_anchor_mean", "full noise, mean"),
                                       ("geom/d_anchor_max", "full noise, max")], "linear"),
    ("Noise: neighbour correlation of the small noise", [("geom/low_corr_h", "horizontal"),
                                                         ("geom/low_corr_v", "vertical"),
                                                         ("geom/low_corr_abs_max", "largest |corr|")], "linear"),
    ("Gradient norm (before clipping)", [("grad_norm", "grad norm")], "log"),
]


def _load(run: Path) -> list[dict]:
    rows = []
    for line in (run / "log.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line being written right now
                pass
    return [r for r in rows if "loss/total" in r or "grad_norm" in r]  # skip counter-training lines


def _config(run: Path) -> dict:
    try:
        import yaml

        return yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def _smooth(y: list[float], window: int) -> list[float]:
    out, acc, buf = [], 0.0, []
    for v in y:
        buf.append(v)
        acc += v
        if len(buf) > window:
            acc -= buf.pop(0)
        out.append(acc / len(buf))
    return out


def plot_run_curves(run_dir: str | Path, out: str | Path | None = None) -> Path | None:
    """Draw the curves of one run. Returns the PNG path, or None if the log is empty."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(run_dir)
    rows = _load(run)
    if not rows:
        return None
    cfg = _config(run)
    counts = (cfg.get("data") or {}).get("counts") or []
    target_n = counts[0] if len(counts) == 1 else None
    band_delta = (cfg.get("geometry") or {}).get("band_delta")
    anchor_delta = (cfg.get("geometry") or {}).get("delta")

    panels = []
    for title, keys, scale in PANELS:
        present = [(k, lab) for k, lab in keys if any(isinstance(r.get(k), (int, float)) for r in rows)]
        if title == "Loss":  # leave out loss terms that are identically zero (inactive)
            present = [(k, lab) for k, lab in present if k == "loss/total"
                       or any(abs(r.get(k, 0.0)) > 1e-12 for r in rows)]
        if present:
            panels.append((title, present, scale))

    ncol = 2
    nrow = math.ceil(len(panels) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.4 * nrow), squeeze=False)
    fig.patch.set_facecolor("#ffffff")
    window = max(1, len(rows) // 40)
    for ax, (title, keys, scale) in zip(axes.flat, panels):
        ax.set_facecolor("#ffffff")
        for i, (k, lab) in enumerate(keys):
            pts = [(r["step"], float(r[k])) for r in rows if isinstance(r.get(k), (int, float))
                   and math.isfinite(float(r[k])) and (scale != "log" or float(r[k]) > 0)]
            if not pts:
                continue
            x, y = zip(*pts)
            c = SERIES[i % len(SERIES)] if i < len(SERIES) else SERIES[-1]
            ax.plot(x, y, color=c, linewidth=1.0, alpha=0.25)
            ax.plot(x, _smooth(list(y), window), color=c, linewidth=2.0, label=lab)
        if title == "Count" and target_n is not None:
            ax.axhline(target_n, color=REF, linewidth=1.5, linestyle="--", label=f"target n = {target_n}")
        if title.startswith("Noise: distance"):
            if band_delta is not None and any(k.startswith("geom/d_low") for k, _ in keys):
                ax.axhline(band_delta, color=REF, linewidth=1.5, linestyle="--", label=f"band δ = {band_delta}")
            elif anchor_delta is not None:
                ax.axhline(anchor_delta, color=REF, linewidth=1.5, linestyle="--", label=f"δ = {anchor_delta}")
        if title.startswith("Noise: neighbour"):
            ax.axhspan(-0.13, 0.13, color=REF, alpha=0.12, linewidth=0, label="real noise (±2σ)")
        ax.set_yscale(scale)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("step", fontsize=9, color=TEXT2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=8)
        handles, _ = ax.get_legend_handles_labels()
        if len(handles) >= 2:
            ax.legend(fontsize=8, frameon=False, labelcolor=TEXT)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    name = cfg.get("experiment", {}).get("name", run.name)
    fig.suptitle(f"{name}  ·  step {rows[-1]['step']}  (thin: raw, thick: moving average of {window} logs)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(out) if out else run / "curves.png"
    fig.savefig(out, dpi=110, facecolor="#ffffff")
    plt.close(fig)
    return out
