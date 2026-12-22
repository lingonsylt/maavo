#!/usr/bin/env python3
"""Makes the small JPEG files next to this script (task M11.3a). They hold no EXIF data; the tests insert it. Needs Pillow, numpy and jpegtran."""
import pathlib
import subprocess
import numpy as np
from PIL import Image

W, H = 48, 32   # no two of the eight orientations look alike
y, x = np.mgrid[0:H, 0:W]
a = np.stack([x * 255 // (W - 1), y * 255 // (H - 1), np.where((x < 16) & (y < 8), 255, 40)], axis=2).astype(np.uint8)
here = pathlib.Path(__file__).parent
im = Image.fromarray(a)
im.save(here / "base.jpg", quality=90, subsampling="4:2:0")
im.save(here / "progressive.jpg", quality=90, progressive=True, subsampling="4:4:4")
im.convert("L").save(here / "grey.jpg", quality=90)

# the same coefficients stored in the plain and in the progressive order: both must decode to the same pixels
noisy = np.clip(a + np.random.default_rng(1).normal(0, 30, a.shape), 0, 255).astype(np.uint8)
Image.fromarray(noisy).save(here / "noisy.jpg", quality=80, subsampling="4:2:0")
subprocess.run(["jpegtran", "-progressive", "-outfile", str(here / "noisy_progressive.jpg"), str(here / "noisy.jpg")], check=True)
