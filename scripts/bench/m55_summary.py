#!/usr/bin/env python3
"""M5.5 summary: python3 -I scripts/bench/m55_summary.py <dir> [<dir>...]  (bench/results/m5.5/<tag>). Per prompt and spec config: decode tok/s median (tokens/round), median over prompts, exactness."""
import re, sys, os, statistics as st
rx = re.compile(r"^(?:spec )?(\S+?)\s*: decode tok/s median ([\d.]+).*?(?:tokens/round ([\d.]+))?")
rx2 = re.compile(r"^(?:spec )?(\S+?)\s*: decode tok/s median ([\d.]+)(.*)")
for d in sys.argv[1:]:
    res = {}; cfgs = []; exact = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".txt") or f == "info.txt": continue
        p = f[:-4]; res[p] = {}
        for l in open(os.path.join(d, f)):
            m = rx2.match(l)
            if m:
                tr = re.search(r"tokens/round ([\d.]+)", m.group(3))
                c = m.group(1).rstrip(":")
                if c not in cfgs and c != "plain": cfgs.append(c)
                res[p][c] = (float(m.group(2)), float(tr.group(1)) if tr else None)
            if "exactness" in l: exact.append((p, l.strip()))
    print(f"\n### {d}\n")
    print("| prompt | plain | " + " | ".join(cfgs) + " |"); print("|" + "---|" * (2 + len(cfgs)))
    for p in res:
        print("| " + p + " | " + (f"{res[p]['plain'][0]:.2f}" if "plain" in res[p] else "-") + " | " + " | ".join((f"{res[p][c][0]:.2f}" + (f" ({res[p][c][1]:.2f})" if res[p][c][1] else "")) if c in res[p] else "-" for c in cfgs) + " |")
    print("| median | " + " | " + " | ".join(f"{st.median([res[p][c][0] for p in res if c in res[p]]):.2f}" for c in cfgs) + " |")
    print("| mean | " + " | " + " | ".join(f"{st.mean([res[p][c][0] for p in res if c in res[p]]):.2f}" for c in cfgs) + " |")
    for p, l in exact: print(f"exactness {p}: {l}")
