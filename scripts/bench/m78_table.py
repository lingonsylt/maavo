#!/usr/bin/env python3
"""M7.8: markdown census table from a maavo-long --mode passes --prof log (WGC lines) and optionally a stamped log (WG78 lines).
usage: m78_table.py <log> [<stamped log>] [N]"""
import re, sys
def parse(path, tag):
    d = {}; cur = None
    for l in open(path):
        m = re.match(r"\s+%s L=(\d+) N=(\d+):" % tag, l)
        if m: cur = int(m[2]); d.setdefault(cur, {}); continue
        m = re.match(r"\s+%s (.{34}) (.*)" % tag, l)
        if m and cur is not None: d[cur][m[1].strip()] = m[2]
    return d
wgc = parse(sys.argv[1], "WGC")
st = parse(sys.argv[2], "WG78") if len(sys.argv) > 2 and sys.argv[2] != "-" else {}
for N in sorted(wgc):
    print(f"\n### N={N}\n")
    print("| phase class | count/pass | work min / med / max (us) | arrival lag (us) | skew last-first (us) | barrier (us) | critical path us/pass (work max + barrier) |")
    print("|---|---:|---|---:|---:|---:|---:|")
    tot = 0.0
    for k, v in wgc[N].items():
        m = re.search(r"work min\s+([\d.-]+) med\s+([\d.-]+) mean\s+([\d.-]+) max\s+([\d.-]+)\s+lag\s+([\d.-]+)\s+skew\s+([\d.-]+)\s+barrier\s+([\d.-]+)\s+spread\s+([\d.-]+)\s+x([\d.]+)", v)
        if not m or float(m[4]) > 1e6 or float(m[4]) <= 0: continue
        mn, md, me, mx, lag, sk, bar, sp, cnt = map(float, m.groups())
        cp = (mx + bar) * cnt; tot += cp
        print(f"| {k} | {cnt:.0f} | {mn:.2f} / {md:.2f} / {mx:.2f} | {lag:.2f} | {sk:.2f} | {bar:.2f} | {cp:.1f} |")
    print(f"| **sum** | | | | | | **{tot:.1f}** |")
