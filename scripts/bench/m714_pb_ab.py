#!/usr/bin/env python3
"""Summary of scripts/bench/m714_pb_ab.sh: per (N, mode) the median over rounds of each variant's per-process median us per repetition,
the paired differences d = B - A, their mean and the 95% t CI (df = rounds - 1). Load averages above 3 in the log are flagged."""
import re, sys, statistics, math, collections
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ab import ci_t
MODE = {0: "qkvz", 1: "ssm_out", 2: "qsa qkv", 3: "qsa o", 4: "hc down", 5: "hc up", 6: "router", 7: "shared gate/up", 8: "MoE gate/up", 9: "GQ",
        10: "MoE down", 11: "GU grouped", 12: "A0", 13: "GDN step"}
data = collections.defaultdict(dict)   # (N, mode) -> {(round, variant): median}
cur, loads = None, []
for line in open(sys.argv[1]):
    m = re.match(r"@ round (\d+) variant (\w) co (\S+) N=(\d+) \S+ load ([0-9.]+)", line)
    if m:
        cur = (int(m[1]), m[2])
        loads.append(float(m[5]))
        continue
    for x in re.findall(r"load ([0-9.]+) [0-9.]+ [0-9.]+", line):
        loads.append(float(x))
    m = re.match(r"phase_bench mode=(\d+) N=(\d+) .*median ([0-9.]+)", line)
    if m and cur:
        data[(int(m[2]), int(m[1]))][cur] = float(m[3])
print(f"max 1-min load in the batch log: {max(loads):.2f}" + ("  -> INVALID (above 3): discard" if max(loads) > 3 else "  (valid)"))
print(f"{'N':>2} {'phase':<15} {'A med us':>9} {'B med us':>9} {'mean d':>8} {'95% t CI':>19} {'d<0':>4}/n  verdict")
for (N, mo) in sorted(data):
    v = data[(N, mo)]
    rounds = sorted({r for r, _ in v})
    pairs = [(v[(r, "A")], v[(r, "B")]) for r in rounds if (r, "A") in v and (r, "B") in v]
    if not pairs:
        continue
    d = [b - a for a, b in pairs]
    lo, hi = ci_t(d)
    verdict = "B faster" if hi < 0 else "B slower" if lo > 0 else "no difference resolved"
    print(f"{N:>2} {MODE.get(mo, mo):<15} {statistics.median(p[0] for p in pairs):9.2f} {statistics.median(p[1] for p in pairs):9.2f} {statistics.mean(d):+8.2f} "
          f"[{lo:+8.2f},{hi:+8.2f}] {sum(x < 0 for x in d):>4}/{len(d)}  {verdict}")
