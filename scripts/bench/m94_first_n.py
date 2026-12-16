#!/usr/bin/env python3
"""M9.4: from MAAVO_M94_TRACE lines in a server log: split decodes where the gap between window passes exceeds 20 ms (a new request), then compare the first N passes
of every decode with the rest (median gap, gather, sync, total in us). Usage: m94_first_n.py server.log [N=8]"""
import sys, statistics as S
N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
segs = []
for l in open(sys.argv[1], errors="replace"):
    if not l.startswith("M94 "): continue
    t = l.split(); d = {t[i]: float(t[i + 1]) for i in range(1, len(t) - 1, 2)}
    if not segs or d["gap"] < 0 or d["gap"] > 20000: segs.append([])
    segs[-1].append(d)
cols = ["gap", "gather", "sync", "total", "minflt"]
print("decode passes | first%d: " % N + " ".join(cols) + " | rest: " + " ".join(cols))
fa = {c: [] for c in cols}; ra = {c: [] for c in cols}
for i, s in enumerate(segs):
    if len(s) < 3 * N: continue
    f, r = s[1:N + 1], s[N + 1:]
    m = lambda rows: " ".join(f"{S.median([x[c] for x in rows]):6.0f}" for c in cols)
    print(f"{i:4d} {len(s):6d} | {m(f)} | {m(r)}")
    for c in cols: fa[c] += [x[c] for x in f]; ra[c] += [x[c] for x in r]
print("ALL  | " + " ".join(f"{S.median(fa[c]):6.0f}" for c in cols) + " | " + " ".join(f"{S.median(ra[c]):6.0f}" for c in cols))
print("mean | " + " ".join(f"{S.mean(fa[c]):6.0f}" for c in cols) + " | " + " ".join(f"{S.mean(ra[c]):6.0f}" for c in cols))
