#!/usr/bin/env python3
"""M11.3b: draws the test images (PPM for maavo-image-parity, PNG for the server) into the directory given as argument. Needs Pillow."""
import sys
from PIL import Image, ImageDraw, ImageFont

FONTS = ("DejaVuSans-Bold.ttf", "NotoSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial_Bold.ttf")


def font(size):
    for name in FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def sign(w, h, lines, size):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    step = h // (len(lines) + 1)
    for i, t in enumerate(lines):
        d.text((w // 2, step * (i + 1)), t, fill="black", font=font(size), anchor="mm")
    return im


def shapes(w, h, squares=(0.1, 0.3)):
    """3 red circles in the upper half, 2 blue squares lower left, 1 green triangle lower right. The default squares touch and look like one rectangle."""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    r = min(w, h) // 10
    for k in (1, 3, 5):
        x, y = w * k // 6, h // 4
        d.ellipse((x - r, y - r, x + r, y + r), fill=(220, 30, 30))
    for k in squares:
        x, y = int(w * k), h * 3 // 4
        d.rectangle((x - r, y - r, x + r, y + r), fill=(30, 60, 220))
    x, y = w * 8 // 10, h * 3 // 4
    d.polygon(((x, y - r), (x - r, y + r), (x + r, y + r)), fill=(20, 160, 60))
    return im


def chart(w, h):
    """bar chart: Mon 3, Tue 7, Wed 5, Thu 9"""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    f = font(h // 16)
    x0, y0, top = w // 8, h * 7 // 8, h // 6
    d.text((w // 2, h // 14), "Visitors per day", fill="black", font=f, anchor="mm")
    d.line((x0, top, x0, y0, w - w // 16, y0), fill="black", width=3)
    unit = (y0 - top) / 10
    for v in range(0, 11, 2):
        d.text((x0 - 10, y0 - v * unit), str(v), fill="black", font=f, anchor="rm")
        d.line((x0, y0 - v * unit, w - w // 16, y0 - v * unit), fill=(210, 210, 210) if v else "black")
    slot = (w - w // 16 - x0) / 4
    for i, (name, v, c) in enumerate((("Mon", 3, "orange"), ("Tue", 7, "steelblue"), ("Wed", 5, "seagreen"), ("Thu", 9, "firebrick"))):
        x = x0 + slot * (i + 0.5)
        d.rectangle((x - slot / 4, y0 - v * unit, x + slot / 4, y0), fill=c)
        d.text((x, y0 + h // 20), name, fill="black", font=f, anchor="mm")
    return im


out = sys.argv[1]
for name, im in {
    "shapes256": shapes(512, 512),                                        # 16 x 16 tokens
    "count256": shapes(512, 512, (0.15, 0.45)),                           # the same with a gap between the squares
    "sign140": sign(448, 320, ["OPEN", "9 TO 17"], 72),                   # 14 x 10
    "sign117": sign(288, 416, ["GATE", "B42"], 80),                       # 9 x 13
    "chart300": chart(640, 480),                                          # 20 x 15
    "sign576": sign(768, 768, ["MAAVO", "7361", "HELLO"], 150),           # 24 x 24
    "shapes576": shapes(768, 768),
    "chart2072": chart(1792, 1184),                                       # 56 x 37
    "shapes256b": shapes(512, 512).transpose(Image.Transpose.FLIP_TOP_BOTTOM),
}.items():
    im.save(f"{out}/{name}.ppm")
    im.save(f"{out}/{name}.png")
    print(name, im.size)
