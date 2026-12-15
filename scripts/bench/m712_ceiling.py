#!/usr/bin/env python3
"""M7.12: ceiling table from m712_ceiling.sh output: per phase cold / flush / hot median (us per repetition), cold-hot per instance, times the instance count per pass."""
import re, sys, collections
names = {0: "gdn qkvz+beta", 1: "gdn ssm_out", 2: "qsa q/k/v/idx", 3: "qsa o", 4: "hc down", 5: "hc up+mix", 6: "router", 7: "shared gate/up (T)"}
count = {0: 30, 1: 30, 2: 10, 3: 10, 4: 81, 5: 81, 6: 40, 7: 40}   # instances per pass: 30 GDN, 10 QSA, 40 layers x (attn+ffn) hc + 1 head, 40 MoE layers
d = collections.defaultdict(dict)
for N in (1, 3):
    for ln in open(f"bench/results/m7.12/ceiling/pb_N{N}.txt"):
        m = re.match(r"phase_bench mode=(\d+) N=(\d+) reps=\d+ hot=(\d) U=\d+ flush_mb=(\d+):.* median ([\d.]+)", ln)
        if not m: continue
        mode, n, hot, fl, med = int(m[1]), int(m[2]), int(m[3]), int(m[4]), float(m[5])
        d[(mode, N)]["hot" if hot else ("flush" if fl else "cold")] = med
for N in (1, 3):
    print(f"\nN={N}\n| phase | count/pass | cold us | flush us | hot us | cold-hot us | ceiling us/pass |\n|---|--:|--:|--:|--:|--:|--:|")
    tot = 0
    for m in range(8):
        r = d[(m, N)]
        c = (r["cold"] - r["hot"]); u = c * count[m]; tot += u
        print(f"| {names[m]} | {count[m]} | {r['cold']:.2f} | {r['flush']:.2f} | {r['hot']:.2f} | {c:.2f} | {u:.0f} |")
    print(f"| total | | | | | | {tot:.0f} |")
