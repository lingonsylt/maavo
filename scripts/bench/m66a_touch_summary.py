#!/usr/bin/env python3
"""M6.6a: summary of a MAAVO_PF_TOUCHSTAT file (lines: T pos0 il routed nonres_routed nonres_all tokcounts...).
Per chunk size T: per (chunk, layer) distinct routed experts, routed non-resident experts (what route-aware staging copies), all non-resident (what the old path
stages, up to stage_cap), and the token-count histogram of the routed non-resident experts. Usage: m66a_touch_summary.py FILE [--min-pos P]"""
import sys, statistics as S
from collections import defaultdict
path = sys.argv[1]
minpos = int(sys.argv[sys.argv.index('--min-pos') + 1]) if '--min-pos' in sys.argv else 0
rows = defaultdict(list)
for l in open(path):
    v = l.split()
    if len(v) < 6: continue
    T, pos0, il, routed, nr, nall = map(int, v[:6])
    if pos0 < minpos: continue
    rows[T].append((pos0, il, routed, nr, nall, list(map(int, v[6:]))))
def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
print(f"file {path}, min pos0 {minpos}")
print("| T | chunks | (chunk, layer) rows | routed distinct: mean | routed non-resident: mean / median / p90 / max | per chunk (40 layers): mean | non-resident (all): mean | tokens per routed non-resident expert: 1 / 2 / 3-4 / 5-8 / >8 |")
print("| --- | --- | --- | --- | --- | --- | --- | --- |")
for T in sorted(rows):
    r = rows[T]
    chunks = defaultdict(int)
    for x in r: chunks[x[0]] += x[3]
    nch = sum(1 for _ in chunks)
    # chunks are identified by pos0; repeated runs of the same pos0 are separate chunks: count lines / 40
    ncl = len(r) / 40.0
    nr = [x[3] for x in r]; ro = [x[2] for x in r]; na = [x[4] for x in r]
    toks = [t for x in r for t in x[5]]
    b = [sum(1 for t in toks if t == 1), sum(1 for t in toks if t == 2), sum(1 for t in toks if 3 <= t <= 4), sum(1 for t in toks if 5 <= t <= 8), sum(1 for t in toks if t > 8)]
    n = max(1, len(toks))
    print(f"| {T} | {ncl:.0f} | {len(r)} | {S.mean(ro):.1f} | {S.mean(nr):.2f} / {S.median(nr):.0f} / {q(nr, 0.9)} / {max(nr)} | {S.mean(nr) * 40:.0f} | {S.mean(na):.1f} | "
          + " / ".join(f"{100.0 * c / n:.0f}%" for c in b) + " |")
