"""Other methods' published images next to images generated here, for the four prompts of Make It Count's Fig. 6.

    python scripts/published_images_figure.py <mic_fig6.png>

The left block is cut from Fig. 6 of Binyamin et al., "Make It Count" (arXiv 2406.10210, CC BY 4.0); the images are
only cropped and resized. The right block uses the same prompts and one starting noise (seed 0, not picked).
"""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
from comparison_grid import RUNS, font, load

fig = Image.open(sys.argv[1]).convert("RGB")
ROWS = [(115, 360), (362, 607), (609, 854), (856, 1101)]
COLS = [("Make It\nCount", 287), ("DALL-E 3", 605), ("Reason Out\nYour Layout", 894), ("SDXL", 1183),
        ("Repeated\nObject", 1472), ("Bounded\nAttention", 1761)]
runs = [("SDXL-Turbo", load("paper_bon", 1)), ("ReNO", load("paper_reno")), ("D2D\n(re-impl.)", load("paper_d2d")),
        ("Method M", load("paper_method_m")), ("Best of 16\n(OWLv2 picks)", load("paper_bon", 16))]
runs = [(n, v) for n, v in runs if v]
items = [json.loads(x) for x in open(ROOT / "benchmarks/paper_figures.jsonl", encoding="utf-8")][:4]
assert all(it["meta"]["figure"] == "Make It Count Fig. 6" for it in items)

S, G, L, T, GAP = 256, 8, 236, 140, 36
x0 = L + len(COLS) * (S + G) + GAP
im = Image.new("RGB", (x0 + len(runs) * (S + G) - G, T + len(items) * (S + G) - G), "white")
dr = ImageDraw.Draw(im)
dr.text((L + (len(COLS) * (S + G) - G) / 2, 0), "Images published in the Make It Count paper", "#555555", font(34), anchor="ma")
dr.text((x0 + (len(runs) * (S + G) - G) / 2, 0), "Generated in this project, same prompts", "#555555", font(34), anchor="ma")
dr.line([(x0 - (GAP + G) / 2, 0), (x0 - (GAP + G) / 2, im.height)], "#999999", 3)
tiles = RUNS / "sheets/published"
tiles.mkdir(parents=True, exist_ok=True)
heads = [n for n, _ in COLS] + [n for n, _ in runs]
xs = [L + c * (S + G) for c in range(len(COLS))] + [x0 + c * (S + G) for c in range(len(runs))]
for n, x in zip(heads, xs):
    dr.multiline_text((x + S / 2, T - 8), n, "black", font(34), anchor="md", align="center")
for r, it in enumerate(items):
    o = it["objects"][0]
    y = T + r * (S + G)
    words = it["prompt"].replace("A photo of ", "").split()
    dr.multiline_text((0, y + S / 2), "\n".join([" ".join(words[:2]), " ".join(words[2:])]), "black", font(34), anchor="lm")
    pics = [fig.crop((c + 2, ROWS[r][0] + 2, c + 232, ROWS[r][1] - 2)) for _, c in COLS]
    pics = [p.crop((0, (p.height - p.width) // 2, p.width, (p.height + p.width) // 2)) for p in pics]
    pics += [Image.open(v[(r, 0)][0]) if (r, 0) in v else Image.new("RGB", (S, S), "#eeeeee") for _, v in runs]
    for n, x, p in zip(heads, xs, pics):
        im.paste(p.resize((S, S), Image.LANCZOS), (x, y))
        p.save(tiles / f"{o['count']}_{o['name']}__{n.replace(chr(10), ' ').replace(' ', '_')}.png")
    print(it["prompt"], {n.split(chr(10))[0]: v[(r, 0)][1] for n, v in runs if (r, 0) in v})
im.save(ROOT / "results/external_comparison/images/make_it_count_fig6_side_by_side.jpg", quality=92)
im.save(tiles / "other_methods.png")
print(im.size)
