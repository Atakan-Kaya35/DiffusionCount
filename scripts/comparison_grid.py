"""Side-by-side images for the prompts printed in other papers' figures (benchmarks/paper_figures.jsonl).

    python scripts/comparison_grid.py --out runs/compare/grids

Every tile is also exported as <out>/tiles/<nn>_<count>_<object>/<method>_s<seed>.png, to place next to the papers'
own images. All our rows share prompt and starting noise; the papers' noises are unknown. The number under a tile is
the YOLOv9 count (OWLv2 for monkey and turtle, which are not COCO classes); green = exact.
"""
import argparse
import json
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/compare"
NOT_COCO = {"monkey", "turtle"}
S = 224


def font(size, bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)


def load(folder, n=None):
    """{(item, seed): (image path, count)} for one method; n selects best-of-n."""
    d = RUNS / folder
    if not (d / "yolo.json").exists():
        return {}
    yolo, out = json.loads((d / "yolo.json").read_text()), {}
    for r in map(json.loads, open(d / "records.jsonl", encoding="utf-8")):
        if n:
            c = min(r["cands"][:n], key=lambda x: (abs(x["owl"] - r["target"]), x["k"]))
            f, own = c["file"], c["owl"]
        else:
            f, own = r["file"], r.get("critic")
        if f in yolo:
            out[(r["item"], r["seed"])] = (d / "images" / f, own if r["object"] in NOT_COCO else yolo[f])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNS / "grids"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    items = [json.loads(x) for x in open(ROOT / "benchmarks/paper_figures.jsonl", encoding="utf-8")]
    # best-of-1 is the prompt-alone image; that folder also stores an OWLv2 count
    rows = {"SDXL-Turbo\nprompt alone": load("paper_bon", 1), "Method M (ours)": load("paper_method_m"),
            "Count check (ours)\nup to 4 tries": load("paper_bon", 4), "Count check (ours)\nup to 16 tries": load("paper_bon", 16),
            "D2D\n(re-implemented)": load("paper_d2d"), "ReNO\n(re-run)": load("paper_reno")}
    rows = {k: v for k, v in rows.items() if v}
    out.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(items):
        o = it["objects"][0]
        d = out / "tiles" / f"{i:02d}_{o['count']}_{o['name'].replace(' ', '_')}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "prompt.txt").write_text(f"{it['prompt']}\n{it['meta']['figure']}\n", encoding="utf-8")
        for name, v in rows.items():
            tag = re.sub(r"\W+", "_", name).strip("_").lower()
            for (item, seed), (p, _) in v.items():
                if item == i:
                    shutil.copy(p, d / f"{tag}_s{seed}.png")
    for fig in dict.fromkeys(it["meta"]["figure"] for it in items):
        idx = [i for i, it in enumerate(items) if it["meta"]["figure"] == fig]
        L, T, cell = 170, 74, S + 30
        im = Image.new("RGB", (L + len(idx) * (S + 8), T + len(rows) * cell), "white")
        dr = ImageDraw.Draw(im)
        for c, i in enumerate(idx):
            words, lines = items[i]["prompt"].split(), [""]
            for w in words:
                if dr.textlength(lines[-1] + " " + w, font(16)) > S - 6:
                    lines.append("")
                lines[-1] = (lines[-1] + " " + w).strip()
            dr.multiline_text((L + c * (S + 8) + S / 2, 6), "\n".join(lines), "black", font(16), anchor="ma",
                              align="center")
        for r, (name, v) in enumerate(rows.items()):
            dr.multiline_text((6, T + r * cell + S / 2), name, "black", font(17, "ours" in name), anchor="lm")
            for c, i in enumerate(idx):
                if (i, a.seed) not in v:
                    continue
                p, n = v[(i, a.seed)]
                x, y, t = L + c * (S + 8), T + r * cell, items[i]["objects"][0]["count"]
                im.paste(Image.open(p).resize((S, S), Image.LANCZOS), (x, y))
                dr.text((x + S / 2, y + S + 3), f"{n} / {t}", "#1a7f37" if n == t else "#b42318", font(18, True),
                        anchor="ma")
        f = out / (re.sub(r"\W+", "_", fig).strip("_").lower() + f"_seed{a.seed}.png")
        im.save(f)
        print(f, im.size)


if __name__ == "__main__":
    main()
