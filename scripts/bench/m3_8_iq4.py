#!/usr/bin/env python3
"""M3.8: compare plain and spec-adaptive decode tok/s medians per prompt of two m41_run.sh result directories.
usage: m3_8_iq4.py <new_dir> <old_dir>"""
import re, sys, os
new, old = sys.argv[1], sys.argv[2]
P = ["chat_1","chat_2","chat_3","code_1","code_2","code_3","math_1","math_2","math_3","ml_de","ml_zh","ml_sv"]
def rd(d, p):
    f = os.path.join(d, p + ".txt")
    if not os.path.exists(f): return None
    t = open(f).read()
    pl = re.search(r"^plain\s*:.*decode tok/s median ([0-9.]+)", t, re.M)
    sa = re.search(r"^spec a\s*:\s*decode tok/s median ([0-9.]+)", t, re.M)
    return (float(pl.group(1)) if pl else None, float(sa.group(1)) if sa else None)
print(f"| prompt | plain old | plain new | d plain | spec-a old | spec-a new | d spec-a |")
print("|---|--:|--:|--:|--:|--:|--:|")
def f(x): return "n/a" if x is None else f"{x:.2f}"
def d(a, b): return "n/a" if a is None or b is None else f"{(b-a)/a*100:+.1f}%"
for p in P:
    o, n = rd(old, p), rd(new, p)
    if o is None or n is None: print(f"| {p} | missing | | | | | |"); continue
    print(f"| {p} | {f(o[0])} | {f(n[0])} | {d(o[0],n[0])} | {f(o[1])} | {f(n[1])} | {d(o[1],n[1])} |")
