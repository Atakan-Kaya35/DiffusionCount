"""Figs. 3-5: the image tiles of the original figures with readable vector labels and the YOLOv9 counts.

    python scripts/make_image_figures.py      # run from the report folder; needs pillow, reportlab, pandas

No image is generated or altered here. The tiles are cut out of the files in figures/src, which are the figures of
the first report version; the counts come from results/external_comparison/images/index.csv.
"""
from io import BytesIO
from pathlib import Path
import pandas as pd
from PIL import Image
from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

FIG = Path(__file__).resolve().parents[1] / "figures"
SRC, INK, SOFT = FIG / "src", HexColor("#1a1a1a"), HexColor("#666666")
for name, file in [("T", "times.ttf"), ("TB", "timesbd.ttf"), ("TI", "timesi.ttf")]:
    pdfmetrics.registerFont(TTFont(name, file))                       # Times New Roman, embedded as a subset


class Page:
    def __init__(self, name, w, h):
        # initialFontName: otherwise reportlab references Helvetica without embedding it, which PDF checks reject
        self.c, self.h = canvas.Canvas(str(FIG / name), pagesize=(w, h), pageCompression=1, initialFontName="T"), h

    def tile(self, im, x, y, s):                                      # y runs downward from the top edge
        b = BytesIO(); im.convert("RGB").save(b, "JPEG", quality=92, subsampling=0); b.seek(0)
        self.c.drawImage(ImageReader(b), x, self.h - y - s, s, s)

    def text(self, t, x, y, size=8, font="T", color=INK, anchor="m"):
        self.c.setFont(font, size); self.c.setFillColor(color)
        {"m": self.c.drawCentredString, "l": self.c.drawString, "r": self.c.drawRightString}[anchor](x, self.h - y, t)

    def side(self, t, x, y, size=8, font="T"):                        # rotated row label
        self.c.saveState(); self.c.translate(x, self.h - y); self.c.rotate(90); self.c.setFillColor(INK)
        self.c.setFont(font, size); self.c.drawCentredString(0, 0, t); self.c.restoreState()

    def badge(self, t, x, y, s, size, bold):                          # count label in the lower left corner of a tile
        f = "TB" if bold else "T"; w = pdfmetrics.stringWidth(t, f, size) + 5
        self.c.setFillColor(Color(1, 1, 1, .9)); self.c.setStrokeColor(white)
        self.c.roundRect(x + 1.5, self.h - y - s + 1.5, w, size + 2, 1.5, stroke=0, fill=1)
        self.text(t, x + 1.5 + w / 2, y + s - 4, size, f)


def examples(s=66, gap=3, left=12, top=11):
    im = Image.open(SRC / "cococount_examples.png")
    cols = [("ten donuts", 19, 10), ("ten sports balls", 19, 10), ("five ties on the grass", 11, 5),
            ("seven cars on the grass", 13, 7), ("seven cell phones", 13, 7), ("seven backpacks", 13, 7)]
    p = Page("cococount_examples.pdf", left + 6 * s + 5 * gap, top + 2 * s + gap)
    for r, (y0, lab) in enumerate([(68, "Prompt alone"), (364, "Method M")]):
        p.side(lab, 8, top + r * (s + gap) + s / 2)
        for c, (prompt, base, ours) in enumerate(cols):
            x, y = left + c * (s + gap), top + r * (s + gap)
            p.tile(im.crop((6 + 262 * c, y0, 262 + 262 * c, y0 + 256)), x, y, s)
            p.badge(f"counted {base if r == 0 else ours}", x, y, s, 7.5, r == 1)
            if r == 0:
                p.text(prompt, x + s / 2, 7.5, 7, "TI")
    p.c.save()


def comparison(s=37, gap=2.5, left=53, split=11, top=31):
    im, idx = Image.open(SRC / "method_comparison.jpg"), pd.read_csv(SRC / "external_images_index.csv")
    x0 = [236, 500, 764, 1028, 1292, 1556, 1856, 2120, 2384, 2648, 2912]
    y0 = [140, 404, 669, 932]
    rows = [("five bowls", "on the ground", "00_5_bowl", 5), ("seven birds", "on the ground", "01_7_bird", 7),
            ("ten backpacks", "on the grass", "02_10_backpack", 10), ("five cows", "on the road", "03_5_cow", 5)]
    head = ["Make It|Count", "DALL-E 3", "Reason Out|Your Layout", "SDXL", "Repeated|Object", "Bounded|Attention*",
            "SDXL-|Turbo", "ReNO", "D2D|(re-impl.)", "Method M", "Best-of-16"]
    ours = {6: "best_of_1", 7: "reno_no_clip", 8: "d2d_reimpl", 9: "method_m", 10: "best_of_16"}
    xs = [left + c * (s + gap) + (split if c > 5 else 0) for c in range(11)]
    p = Page("method_comparison.pdf", xs[-1] + s, top + 4 * s + 3 * gap)
    p.text("Images published in the Make It Count paper", (xs[0] + xs[5] + s) / 2, 7, 8, color=SOFT)
    p.text("Our runs, seed 0 (number: YOLOv9 count)", (xs[6] + xs[10] + s) / 2, 7, 8, color=SOFT)
    p.c.setStrokeColor(SOFT); p.c.setLineWidth(.5); xm = (xs[5] + s + xs[6]) / 2; p.c.line(xm, 0, xm, p.h)
    for c, h in enumerate(head):
        for i, line in enumerate(reversed(h.split("|"))):
            p.text(line, xs[c] + s / 2, top - 3 - 8 * i, 7.5)
    for r, (a, b, folder, n) in enumerate(rows):
        y = top + r * (s + gap)
        p.text(a, 0, y + s / 2 - 1, 8, "TI", anchor="l"); p.text(b, 0, y + s / 2 + 8, 8, "TI", anchor="l")
        for c in range(11):
            p.tile(im.crop((x0[c], y0[r], x0[c] + 256, y0[r] + 256)), xs[c], y, s)
            if c in ours:
                k = int(idx[idx.file == f"{folder}/{ours[c]}.jpg"].yolov9_count.iloc[0])
                p.badge(str(k), xs[c], y, s, 7.5, k == n)
    p.c.save()


def silhouettes(rows=((0, "Yellow", "triangles"), (2, "Purple", "crosses")), s=34, gap=1.5, left=66, top=10):
    im = Image.open(SRC / "silhouette_joint256_grid.png")
    p = Page("silhouette_grid.pdf", left + 10 * s + 9 * gap, top + 2 * len(rows) * (s + gap) + 4 * (len(rows) - 1))
    for n in range(10):
        p.text(f"{n + 1}", left + n * (s + gap) + s / 2, 7, 8)
    p.text("requested ", left - 8, 7, 8, anchor="r"); p.text("n", left - 4, 7, 8, "TI", anchor="r")
    for i, (r0, colour, shape) in enumerate(rows):
        for j, lab in enumerate(("prompt alone", "pipeline")):
            y = top + (2 * i + j) * (s + gap) + 4 * i
            p.text(lab, left - 4, y + s / 2 + 3, 8, anchor="r")
            for n in range(10):
                p.tile(im.crop((190 + 112 * n, 22 + 112 * (r0 + j), 302 + 112 * n, 134 + 112 * (r0 + j))),
                       left + n * (s + gap), y, s)
        mid = top + (2 * i + 1) * (s + gap) + 4 * i
        p.side(f"{colour} {shape}", 8, mid)
    p.c.save()


if __name__ == "__main__":
    examples(); comparison(); silhouettes()
