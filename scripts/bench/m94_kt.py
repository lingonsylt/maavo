#!/usr/bin/env python3
"""M9.4: GPU idle between consecutive decode_window kernels from a rocprofv3 kernel trace. Segments start where the gap exceeds 20 ms.
Usage: m94_kt.py kt_kernel_trace.csv [kernel-name-substring=decode_window_n1]"""
import csv, sys, statistics as S
key = sys.argv[2] if len(sys.argv) > 2 else "decode_window_n1"
rows = []
for r in csv.DictReader(open(sys.argv[1])):
    if key in r["Kernel_Name"]: rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"])))
rows.sort(); segs = [[]]
for i, (s, e) in enumerate(rows):
    if i and s - rows[i - 1][1] > 20e6: segs.append([])
    segs[-1].append((s, e))
print("seg n | kernel us med | gap us med (first 8 / rest) | gap p90")
for i, g in enumerate(segs):
    if len(g) < 30: continue
    k = [(b - a) / 1e3 for a, b in g]; gp = [(g[j][0] - g[j - 1][1]) / 1e3 for j in range(1, len(g))]
    print(f"{i:3d} {len(g):4d} | {S.median(k):8.0f} | first8 {S.median(gp[:8]):6.0f} rest {S.median(gp[8:]):6.0f} | p90 {sorted(gp)[int(.9*len(gp))]:6.0f}  mean first8 {S.mean(gp[:8]):.0f} rest {S.mean(gp[8:]):.0f}")
