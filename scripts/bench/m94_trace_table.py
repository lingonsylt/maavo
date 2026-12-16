#!/usr/bin/env python3
"""M9.4: summarize MAAVO_M94_TRACE lines (stderr of maavo-long etc.). A segment starts when pos does not continue the previous pass.
Usage: m94_trace_table.py <stderr file> [--first N] ; prints per segment: passes, median per column (us), and the first-N vs rest medians."""
import re, sys, statistics as S
cols = ["gap", "gather", "copies", "check", "pbegin", "launch", "tail", "sync", "route", "post", "total"]
segs = []; prev = None
for ln in open(sys.argv[1], errors="replace"):
    if not ln.startswith("M94 "): continue
    t = ln.split(); d = {t[i]: float(t[i + 1]) for i in range(1, len(t) - 1, 2)}
    if prev is None or d["pos"] != prev: segs.append([])
    segs[-1].append(d); prev = d["pos"] + d["n"]
first = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--first" else 8
print("seg passes n pos0 | " + " ".join(f"{c:>7}" for c in cols))
for i, s in enumerate(segs):
    if len(s) < 20: continue
    m = lambda rows: " ".join(f"{S.median([r[c] for r in rows]):7.0f}" for c in cols)
    print(f"{i:3d} {len(s):4d} {int(s[0]['n'])} {int(s[0]['pos']):6d} | {m(s[1:])}   (host-only = total - sync)")
    if len(s) > 4 * first: print(f"    first {first}      | {m(s[1:first+1])}\n    rest          | {m(s[first+1:])}")
