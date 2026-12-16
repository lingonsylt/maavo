#!/usr/bin/env python3
"""M10.1 item 6: chunk time vs chunk size at depth, from the fit_<depth>.log files (median of 4 runs of one chunk of c tokens on a prefix state of <depth> tokens).
Fits t(c) = a + b c by least squares over the chunk sizes >= cmin, compares with the design's t(c) = 69.3 + 0.2966 c (M6.3 at 16K), prints the floor below ~128 tokens.
Usage: m10_1_fit.py LOGDIR"""
import re, sys
import numpy as np
D = sys.argv[1]
print('design t(c) = 69.3 + 0.2966 c')
for P in (16384, 32768, 58000):
    pts = {}
    for ln in open(f'{D}/fit_{P}.log'):
        m = re.search(r'(\d+) tokens at \d+: median ([\d.]+) ms', ln)
        if m: pts[int(m.group(1))] = float(m.group(2))
    cs = sorted(pts)
    print(f'depth {P}: ' + ', '.join(f'{c}: {pts[c]:.1f}' for c in cs) + ' ms')
    for cmin in (512, 1024):
        x = np.array([c for c in cs if c >= cmin], float); y = np.array([pts[c] for c in cs if c >= cmin])
        b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
        print(f'   fit c >= {cmin}: t = {a:.1f} + {b:.4f} c ms  (max residual {np.abs(res).max():.1f} ms); asymptotic rate {1000/b:.0f} tok/s; t(1024) fit {a+b*1024:.0f}, t(4096) fit {a+b*4096:.0f}')
    print('   design at these c: ' + ', '.join(f'{c}: {69.3+0.2966*c:.0f}' for c in cs))
    print('   tok/s measured: ' + ', '.join(f'{c}: {c/pts[c]*1000:.0f}' for c in cs))
