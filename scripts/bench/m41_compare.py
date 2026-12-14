#!/usr/bin/env python3
"""Compare two m41_run.sh result directories: plain and spec-adaptive decode tok/s medians per prompt (values as printed by maavo-run).
usage: m41_compare.py <old_dir> <new_dir>"""
import re, sys, os

def read(d):
    out = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith(".txt") or f.startswith("lat_") or f in ("info.txt", "free_samples.txt"):
            continue
        t = open(os.path.join(d, f)).read()
        p = re.search(r"^plain\s*:.*?decode tok/s median ([0-9.]+)", t, re.M)
        a = re.search(r"^spec a\s*:.*?decode tok/s median ([0-9.]+)", t, re.M)
        ex = "exactness: all speculative outputs equal the plain greedy output" in t
        out[f[:-4]] = (float(p.group(1)) if p else None, float(a.group(1)) if a else None, ex)
    return out

old, new = read(sys.argv[1]), read(sys.argv[2])
print("| prompt | plain old | plain new | delta % | spec a old | spec a new | delta % | exact (new) |")
print("|---|---|---|---|---|---|---|---|")
dp, da = [], []
for k in sorted(set(old) | set(new)):
    o, n = old.get(k), new.get(k)
    if not o or not n or None in (o[0], o[1], n[0], n[1]):
        print(f"| {k} | missing | | | | | | |"); continue
    x, y = (n[0] / o[0] - 1) * 100, (n[1] / o[1] - 1) * 100
    dp.append(x); da.append(y)
    print(f"| {k} | {o[0]:.2f} | {n[0]:.2f} | {x:+.2f} | {o[1]:.2f} | {n[1]:.2f} | {y:+.2f} | {'yes' if n[2] else 'NO'} |")
if dp:
    import statistics as st
    print(f"\nmean delta plain {st.mean(dp):+.2f} %, spec a {st.mean(da):+.2f} % over {len(dp)} prompts; plain min/max {min(dp):+.2f}/{max(dp):+.2f}, spec a min/max {min(da):+.2f}/{max(da):+.2f}")
