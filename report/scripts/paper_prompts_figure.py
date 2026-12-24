"""Figure with the prompts of CountCluster's Fig. 9, one row per method, same noise (seed 0)."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from comparison_grid import font, load  # noqa: E402

items = [json.loads(x) for x in open(ROOT / "benchmarks/paper_figures.jsonl", encoding="utf-8")]
idx = [i for i, it in enumerate(items) if it["meta"]["figure"] == "CountCluster Fig. 9"]
rows = [("Prompt\nalone", load("paper_bon", 1)), ("Method M\n(ours)", load("paper_method_m")),
        ("Count\ncheck\n(ours)", load("paper_bon", 16)), ("D2D\n(re-impl.)", load("paper_d2d"))]
S, G, L, T = 256, 8, 178, 50
im = Image.new("RGB", (L + len(idx) * (S + G) - G, T + len(rows) * (S + 46)), "white")
dr = ImageDraw.Draw(im)
for c, i in enumerate(idx):
    dr.text((L + c * (S + G) + S / 2, 4), items[i]["prompt"].replace("A photo of ", ""), "black", font(34), anchor="ma")
for r, (name, v) in enumerate(rows):
    dr.multiline_text((0, T + r * (S + 46) + S / 2), name, "black", font(34, "ours" in name), anchor="lm")
    for c, i in enumerate(idx):
        (p, n), t = v[(i, 0)], items[i]["objects"][0]["count"]
        x, y = L + c * (S + G), T + r * (S + 46)
        im.paste(Image.open(p).resize((S, S), Image.LANCZOS), (x, y))
        dr.text((x + S / 2, y + S + 3), f"{n} / {t}", "#1a7f37" if n == t else "#b42318", font(34, True), anchor="ma")
im.save(ROOT / "report/figures/paper_prompts.jpg", quality=92)
print(im.size)
