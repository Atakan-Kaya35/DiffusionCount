"""Panels of our images laid out exactly like other papers' figures, to place next to (or under) the originals.

    python scripts/matching_panels.py        # writes runs/compare/grids/panels/

Sizes and tile positions follow the arXiv image files: CountCluster Fig. 9 (1340x1719, prompts in rows; put the panel
to its right) and D2D Figs. 11 and 12 (1738x2002 and 1698x1976, prompts in columns; put the panel below).
"""
import json

from PIL import Image, ImageDraw

from comparison_grid import ROOT, RUNS, font, load

ROWS9 = [61, 245, 429, 613, 796, 981, 1165, 1348, 1532]
WIDE = {"D2D Fig. 11": (1738, [230, 533, 836, 1138, 1441], 294), "D2D Fig. 12": (1698, [177, 482, 787, 1092, 1397], 296)}


def main():
    items = [json.loads(x) for x in open(ROOT / "benchmarks/paper_figures.jsonl", encoding="utf-8")]
    runs = [("SDXL-Turbo", load("paper_bon", 1)), ("ReNO", load("paper_reno")), ("D2D (re-impl.)", load("paper_d2d")),
            ("Method M (ours)", load("paper_method_m")), ("Count check (ours)", load("paper_bon", 16))]
    runs = [(n, v) for n, v in runs if v]
    out = RUNS / "grids/panels"
    out.mkdir(parents=True, exist_ok=True)
    pick = lambda fig: [i for i, it in enumerate(items) if it["meta"]["figure"] == fig]  # noqa: E731

    s, g = 179, 17
    im = Image.new("RGB", (len(runs) * (s + g), 1719), "white")
    dr = ImageDraw.Draw(im)
    for c, (n, v) in enumerate(runs):
        dr.multiline_text((c * (s + g) + s / 2, 52), n.replace(" (", "\n("), "black", font(20, "ours" in n), anchor="md",
                          align="center")
        for y, i in zip(ROWS9, pick("CountCluster Fig. 9")):
            if (i, 0) in v:
                im.paste(Image.open(v[(i, 0)][0]).resize((s, s), Image.LANCZOS), (c * (s + g), y))
    im.save(out / "countcluster_fig9_place_right.png")
    for fig, (w, xs, s) in WIDE.items():
        im = Image.new("RGB", (w, len(runs) * (s + 9)), "white")
        dr = ImageDraw.Draw(im)
        for r, (n, v) in enumerate(runs):
            y = r * (s + 9)
            dr.multiline_text(((xs[0] - 8) / 2, y + s / 2), n.replace(" (", "\n("), "black", font(25, "ours" in n),
                              anchor="mm", align="center")
            for x, i in zip(xs, pick(fig)):
                if (i, 0) in v:
                    im.paste(Image.open(v[(i, 0)][0]).resize((s, s), Image.LANCZOS), (x, y))
        im.save(out / f"{fig.lower().replace(' fig. ', '_fig')}_place_below.png")
    print(sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
