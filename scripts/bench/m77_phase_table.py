#!/usr/bin/env python3
"""M7.7: compare the per-phase profile (maavo-long --mode passes --prof) of several logs. usage: m77_phase_table.py <log> <log> ... [-- filter-substring]"""
import re, sys, collections
def load(path):
    d = collections.defaultdict(dict); cur = None
    for l in open(path):
        m = re.match(r'  PROF L=(\d+) N=(\d+): sum of phases ([\d.]+) us/pass \(host mean ([\d.]+)', l)
        if m: cur = (int(m[1]), int(m[2])); d[cur]['_sum of phases'] = float(m[3]); d[cur]['_host mean'] = float(m[4]); continue
        m = re.match(r'    PH (.{34}) +([\d.]+) us/pass', l)
        if m and cur: d[cur][m[1].strip()] = float(m[2])
    return d
args = sys.argv[1:]; filt = None
if '--' in args: i = args.index('--'); filt = args[i + 1]; args = args[:i]
logs = [load(a) for a in args]
keys = list(logs[0][next(iter(logs[0]))].keys())
cfgs = sorted(logs[0].keys())
for c in cfgs:
    print(f"L={c[0]} N={c[1]}")
    for k in keys:
        if filt and filt not in k and not k.startswith('_'): continue
        print("  %-34s" % k + " ".join("%9.1f" % lg[c].get(k, 0) for lg in logs))
