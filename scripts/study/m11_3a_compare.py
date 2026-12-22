#!/usr/bin/env python3
"""Task M11.3a: compares the server's image decoder with Pillow, and makes the files of the timing run.

usage: m11_3a_compare.py <maavo-image binary> <new work directory>
PNG must be identical, JPEG reports the largest and mean difference. Interlaced PNG and CMYK JPEG are written by ImageMagick and Pillow. The same coefficients stored
as a plain and as a progressive JPEG (jpegtran) must give the same pixels. Needs Pillow, numpy, ImageMagick and jpegtran.
"""
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps

tool, work = sys.argv[1], pathlib.Path(sys.argv[2])
work.mkdir(parents=True)
rng = np.random.default_rng(1)


def photo(w, h):
    """Smooth shapes with fine noise, so that the file sizes are like a photo's."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.stack([np.sin(x / 97 + y / 211 * k) * 70 + np.cos(y / 53 * k + x / 307) * 50 + 128 for k in (1, 2, 3)], axis=2)
    return np.clip(a + rng.normal(0, 4, a.shape), 0, 255).astype(np.uint8)


def screenshot(w, h):
    """Flat areas with text-like marks."""
    a = np.full((h, w, 3), 245, np.uint8)
    a[:, : w // 6] = (40, 44, 52)
    marks = rng.random((h // 4, w // 2)) < 0.3
    a[: h // 4 * 4 // 2, : w // 2 * 2][np.repeat(np.repeat(marks, 2, 0), 2, 1)[: h // 4 * 4 // 2, : w // 2 * 2]] = (30, 30, 30)
    return a


def ours(path):
    out = path.with_suffix(path.suffix + ".ppm")
    subprocess.run([tool, "decode", str(path), str(out)], check=True)
    return np.asarray(Image.open(out)).astype(int)


def on_white(rgba):
    a = rgba[..., 3:].astype(int)
    return (rgba[..., :3].astype(int) * a + 255 * (255 - a) + 127) // 255


small = photo(203, 101)
alpha = rng.integers(0, 256, (101, 203, 1), dtype=np.uint8)
rgba = np.concatenate([small, alpha], axis=2)
png = {
    "rgb": Image.fromarray(small),
    "rgba": Image.fromarray(rgba),
    "grey": Image.fromarray(small[..., 0]),
    "grey_alpha": Image.fromarray(rgba[..., [0, 3]], "LA"),
    "bilevel": Image.fromarray(small[..., 0]).convert("1"),
    "palette": Image.fromarray(small).quantize(200),
    "palette_4bit": Image.fromarray(small).quantize(13),
    "palette_alpha": Image.fromarray(rgba).quantize(100, method=Image.Quantize.FASTOCTREE),
}
bad = 0
for name, im in png.items():
    p = work / f"{name}.png"
    im.save(p)
    q = work / f"{name}_interlaced.png"
    subprocess.run(["magick", str(p), "-interlace", "PNG", str(q)], check=True)
    for f in (p, q):
        ref = Image.open(f)
        want = on_white(np.asarray(ref.convert("RGBA")))
        diff = np.abs(ours(f) - want).max()
        bad += diff != 0
        print(f"PNG  {f.name:28s} mode {ref.mode:5s} largest difference {diff}")
# 16 bits: Pillow has no 16-bit RGB, so ImageMagick writes the files and the reference is the high byte of the known samples
wide = rng.integers(0, 65536, (101, 203, 3), dtype=np.uint16)
for name, kind, data in (("rgb16", "rgb", wide), ("grey16", "gray", wide[..., 0])):
    raw = work / f"{name}.{kind}"
    raw.write_bytes(data.astype("<u2").tobytes())
    f = work / f"{name}.png"
    subprocess.run(["magick", "-size", "203x101", "-depth", "16", "-endian", "LSB", str(raw), "-define", "png:bit-depth=16", str(f)], check=True)
    depth = f.read_bytes()[24]
    want = (data >> 8).astype(int)
    diff = np.abs(ours(f) - (want if want.ndim == 3 else want[..., None])).max()
    bad += diff != 0
    print(f"PNG  {f.name:28s} bit depth in the file {depth}, against the known samples: largest difference {diff}")

for name, args in {
    "q90_420": dict(quality=90, subsampling="4:2:0"),
    "q90_422": dict(quality=90, subsampling="4:2:2"),
    "q90_444": dict(quality=90, subsampling="4:4:4"),
    "q50_420": dict(quality=50, subsampling="4:2:0"),
    "progressive_420": dict(quality=90, subsampling="4:2:0", progressive=True),
    "grey": dict(quality=90),
    "cmyk": dict(quality=90),
}.items():
    f = work / f"{name}.jpg"
    im = Image.fromarray(small)
    if name in ("grey", "cmyk"):
        im = im.convert("L" if name == "grey" else "CMYK")
    im.save(f, **args)
    d = np.abs(ours(f) - np.asarray(Image.open(f).convert("RGB")).astype(int))
    print(f"JPEG {f.name:28s} largest difference {d.max()}, mean {d.mean()}")
differ = 0
for t in range(60):
    w, h = (int(v) for v in rng.integers(20, 700, 2))
    noisy = np.clip(photo(w, h) + rng.normal(0, (0, 5, 30)[t % 3], (h, w, 3)), 0, 255).astype(np.uint8)
    f, p = work / "plain.jpg", work / "plain_progressive.jpg"
    Image.fromarray(noisy).save(f, quality=int(rng.integers(40, 97)), subsampling=("4:2:0", "4:4:4", "4:2:2")[t // 3 % 3])
    subprocess.run(["jpegtran", "-progressive", "-outfile", str(p), str(f)], check=True)
    differ += not np.array_equal(ours(f), ours(p))
bad += differ
print(f"JPEG plain against progressive, same coefficients: {differ} of 60 images differ")
for o in range(1, 9):
    f = work / f"exif{o}.jpg"
    ex = Image.Exif()
    ex[0x0112] = o
    Image.fromarray(small).save(f, quality=90, subsampling="4:4:4", exif=ex)
    want = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB")).astype(int)
    got = ours(f)
    print(f"JPEG {f.name:28s} size equal: {got.shape == want.shape}, largest difference {np.abs(got - want).max() if got.shape == want.shape else 'none'}")

Image.fromarray(screenshot(1920, 1080)).save(work / "time_screenshot_1920x1080.png")
Image.fromarray(photo(1920, 1080)).save(work / "time_photo_1920x1080.png")
big = photo(4032, 3024)
Image.fromarray(big).save(work / "time_photo_4032x3024.jpg", quality=90)
ex = Image.Exif()
ex[0x0112] = 6
Image.fromarray(big).save(work / "time_photo_4032x3024_turned.jpg", quality=90, exif=ex)
Image.fromarray(photo(512, 512)).save(work / "time_photo_512x512.png")
print("files that must be equal and differ:", int(bad))
sys.exit(int(bad != 0))
