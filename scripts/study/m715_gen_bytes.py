#!/usr/bin/env python3
"""M7.15: per-subset (generated vs teacher-forced) candidate stats and bytes for the bits4 design, including the N=3
window unions (windows rebuilt exactly as in m715_headscreen.py). Same time model as m715_bytes.py."""
import sys
import numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
tags, pos = z["tags"], z["pos"]
P = len(tags)
win = []
i = 0
while i + 2 < P:
    if tags[i] == tags[i + 2] and pos[i + 2] == pos[i] + 2:
        win.append(i); i += 3
    else:
        i += 1
win = np.array(win)
V, RB, FULL = 248320, 1680, 248320 * 1680
T = {1: 746.9, 3: 845.9}
print("| design | K | subset | N | positions or windows | candidates mean | p50 | p90 | p99 | max | split-plane bytes | % of head | implied us | saved us |")
print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for b in (3, 4):
    sk = b * 2048 // 8 + 8 * 18 + 8 * 2
    lo = (6 - b) * 2048 // 8
    for K in (1, 20):
        c1 = z[f"bits{b}_K{K}"]
        c3 = z[f"bits{b}_K{K}_u3"]
        assert len(c3) == len(win)
        for sub in ("gen", "tf"):
            m1 = np.char.startswith(tags.astype(str), sub + "_")
            m3 = m1[win]
            for N, c in ((1, c1[m1]), (3, c3[m3])):
                mean = c.mean()
                by = V * sk + mean * lo
                t = T[N] * by / FULL
                print(f"| bits{b} | {K} | {sub} | {N} | {len(c)} | {mean:.2f} | {np.percentile(c,50):.0f} | {np.percentile(c,90):.0f} | {np.percentile(c,99):.1f} | {c.max()} | {by:.0f} | {100*by/FULL:.2f} | {t:.1f} | {T[N]-t:.1f} |")
