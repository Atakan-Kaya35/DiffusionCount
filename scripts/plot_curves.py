"""Draw training curves (losses, counts, noise health, gradient norm) from a run's log.jsonl.

    python scripts/plot_curves.py runs/m_overfit_apples_n5_sdxl
    python scripts/plot_curves.py runs/method_a runs/method_c      # one curves.png per run

Writes <run>/curves.png. Works on a run that is still training. Training also redraws it
at every preview step and at the end.
"""
import argparse

from _common import ROOT  # noqa: F401  (puts the repo on sys.path)

from countsampler.utils.plotting import plot_run_curves


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories containing log.jsonl")
    args = ap.parse_args()
    for run in args.runs:
        out = plot_run_curves(run)
        print(f"{run}: {out if out else 'no training log lines yet'}")


if __name__ == "__main__":
    main()
