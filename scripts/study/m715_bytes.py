#!/usr/bin/env python3
"""M7.15: bytes per pass and implied head-phase time from the candidate counts (analysis/headscreen.json).
Model (assumption, not measured): the head phase time scales with the bytes it reads; measured head phase
(bench/results/m7.8/table_final.md, critical path work max + barrier): N=1 746.9 us, N=3 845.9 us, for 417,177,600 bytes.
Layouts for the b-bit sketch of Q6_K:
  full-row refine: sketch = b bits/weight + 8 x (16 int8 sc + fp16 d) + 8 fp16 residual norms; candidates re-read the 1680 B row
  split planes:    the same sketch, candidates read only the missing (6-b) low bits per weight ((6-b)*256 B per row)"""
import json, sys
r = json.load(open(sys.argv[1]))
V, RB = r["V"], r["row_bytes"]
FULL = V * RB
T = {"1": 746.9, "3": 845.9}
print(f"full head {FULL} B")
print("| design | K | N | candidates mean | candidates p50 / p99 / max | bytes full-row refine | % | us | bytes split planes | % | us |")
print("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
for b in (2, 3, 4):
    d = r["designs"]["bits%d" % b]
    sk = b * 2048 // 8 + 8 * 18 + 8 * 2
    lo = (6 - b) * 2048 // 8
    for K in ("1", "20"):
        for N, st in (("1", d["groups"]["all"][K]), ("3", d["union3"][K])):
            c = st["mean"]
            bf = V * sk + c * RB
            bs = V * sk + c * lo
            print(f"| bits{b} (sketch {sk} B/row) | {K} | {N} | {c:.2f} | {st['p50']:.0f} / {st['p99']:.1f} / {st['max']:.0f} | {bf:.0f} | {100*bf/FULL:.2f} | {T[N]*bf/FULL:.1f} | {bs:.0f} | {100*bs/FULL:.2f} | {T[N]*bs/FULL:.1f} |")
