"""The comparison tables must match the raw records they are built from."""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/external_comparison"
TABLES = ("per_image.csv", "best_of_n_tries.csv", "summary.csv", "by_requested_count.csv", "pairwise_tests.csv")


def rows(name):
    return list(csv.DictReader(open(DATA / name, encoding="utf-8")))


def test_tables_rebuild_from_raw():
    before = {t: (DATA / t).read_text(encoding="utf-8") for t in TABLES}
    subprocess.run([sys.executable, str(ROOT / "scripts/export_comparison.py")], check=True, capture_output=True)
    assert before == {t: (DATA / t).read_text(encoding="utf-8") for t in TABLES}


def test_summary_matches_per_image():
    images = rows("per_image.csv")
    for s in rows("summary.csv"):
        if s["subset"] != "cococount_161x4":
            continue
        d = [r for r in images if r["benchmark"] == "cococount" and r["method"] == s["method"]]
        assert len(d) == int(s["images"]) == 644
        exact = 100 * sum(r["yolov9_count"] == r["requested"] for r in d) / len(d)
        assert abs(exact - float(s["exact_pct"])) < 1e-3


def test_every_indexed_image_exists():
    index = rows("images/index.csv")
    assert index and all((DATA / "images" / r["file"]).exists() for r in index)
