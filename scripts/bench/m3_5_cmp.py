#!/usr/bin/env python3
# compare per-phase profiles (window N phase tables) of several runs: m3_5_cmp.py file1 file2 ... (prints us/pass per phase)
import re, sys
def load(p):
    d = {}
    on = False
    for l in open(p):
        if 'phase profile' in l and l.startswith('window N='): on = True; continue
        if on:
            m = re.match(r'\s+(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)$', l)
            if m and not l.strip().startswith('phase'): d[m.group(1)] = float(m.group(2))
            m2 = re.match(r'\s+total ([\d.]+)', l)
            if m2: d['TOTAL'] = float(m2.group(1))
    return d
fs = sys.argv[1:]
ds = [load(f) for f in fs]
keys = list(ds[0].keys())
print(f"{'phase':34s}" + ''.join(f"{f.split('/')[-1][:14]:>15s}" for f in fs))
for k in keys:
    print(f"{k:34s}" + ''.join(f"{d.get(k, float('nan')):15.1f}" for d in ds))
