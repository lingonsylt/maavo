#!/usr/bin/env python3
"""Paired evaluation of maavo-round-replay outputs. Usage: round_ab.py <prefix.mode> [base arm]
Reads <prefix>.out (S lines) and <prefix>.err (M95R lines: per-round draft / verify ms). Rounds are paired by index within a prompt; repeats of a prompt are averaged first;
the interval is a 95% t interval over prompts. first8: rounds 0..7 after the prefill, rest: the others."""
import re, sys
from collections import defaultdict
from statistics import mean, stdev, median
T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131]
pre = sys.argv[1]
runs, cur = {}, None
for l in open(pre + ".err"):
    if m := re.match(r"RUN (\d+) prompt (\d+) arm (\d+) rep (-?\d+)", l):
        cur = tuple(map(int, m.groups())); runs[cur] = []
    elif cur and (m := re.match(r"M95R P=(\d+) k=(\d) m=(\d) nc=(\d)(?: steps=\d)? draft_ms=([\d.]+) verify_ms=([\d.]+)", l)):
        g = m.groups(); runs[cur].append((int(g[1]), int(g[3]), float(g[4]), float(g[5])))
slines = [l for l in open(pre + ".out") if l.startswith("S run")]
bad = [l.strip() for l in open(pre + ".out") if l.startswith("MISMATCH")]
arms = sorted({r[2] for r in runs})
base = int(sys.argv[2]) if len(sys.argv) > 2 else arms[0]
print(pre, "| runs", len(slines), "| mismatches", len(bad), "| slots", sorted({re.search(r"slots (\d+)", l).group(1) for l in slines}))
for b in bad[:5]: print("  ", b)
# stalls: a round more than 60 ms above the median of the same round over all runs is dropped in every run of that prompt (module load at an arm's first use, host hiccups); counted and printed
byround = defaultdict(list)
for (run, p, a, rep), rs in runs.items():
    for i, r in enumerate(rs): byround[p, i].append((r[2] + r[3], a, rep))
stall = {k for k, v in byround.items() if max(x[0] for x in v if x[2] >= 0) > median(x[0] for x in v) + 60}
print("rounds dropped as stalls (prompt, index, arm, ms):", [(k[0], k[1], max(byround[k])[1], round(max(byround[k])[0], 1)) for k in sorted(stall)])
runs = {k: [r if (k[1], i) not in stall else None for i, r in enumerate(rs)] for k, rs in runs.items()}
val = defaultdict(lambda: defaultdict(list))   # (sel, metric) -> (prompt, arm) -> [mean per repeat]
for (run, p, a, rep), rs in runs.items():
    if rep < 0 or not rs: continue
    for sel, part in (("all", rs), ("first8", rs[:8]), ("rest", rs[8:])):
        part = [r for r in part if r]
        if not part: continue
        val[sel, "draft"][p, a].append(mean(r[2] for r in part))
        val[sel, "verify"][p, a].append(mean(r[3] for r in part))
        val[sel, "round"][p, a].append(mean(r[2] + r[3] for r in part))
        val[sel, "medround"][p, a].append(median(r[2] + r[3] for r in part))
prompts = sorted({p for (p, a) in val["all", "round"]})
print("rounds per run:", {p: len(next(rs for k, rs in runs.items() if k[1] == p)) for p in prompts})
for sel in ("all", "first8", "rest"):
    for met in ("draft", "verify", "round", "medround"):
        v = val[sel, met]
        b = [mean(v[p, base]) for p in prompts]
        line = f"{sel:7s}{met:9s} base {mean(b):8.3f}"
        for a in arms:
            if a == base: continue
            d = [mean(v[p, a]) - mean(v[p, base]) for p in prompts]
            h = T95[min(len(d) - 1, 15)] * stdev(d) / len(d) ** .5 if len(d) > 1 else float("nan")
            line += f" | arm {a}: {mean(d):+.3f} [{mean(d) - h:+.3f}, {mean(d) + h:+.3f}]"
        print(line)
shape = defaultdict(lambda: defaultdict(list))
for (run, p, a, rep), rs in runs.items():
    if rep < 0: continue
    for r in filter(None, rs[8:]): shape[r[1], r[0]][a].append(r[2])
print("draft ms by shape (rest, median): " + "; ".join(f"nc{n}k{k} " + "/".join(f"{median(d[a]):.3f}" for a in arms) + f" n={len(d[base])}" for (n, k), d in sorted(shape.items()) if len(d[base]) > 5))
for a in arms:
    q = [l for l in slines if f" arm {a} " in l and "rep -1" not in l]
    g = lambda k: sum(float(re.search(rf" {k} ([\d.]+)", l).group(1)) for l in q)
    n = g("rounds")
    print(f"arm {a}: rounds {n:.0f} tok/round {g('tokens') / n:.3f} sample_ms/round {g('sample_ms') / n:.3f} gather/round {g('gather_ms') / n:.3f} mtp miss/round {g('mtp_miss') / n:.2f} of {g('mtp_sel') / n:.1f}; "
          f"trunk+mtp miss/round {g('miss') / n:.2f}; decode tok/s {g('tokens') / g('decode_s'):.2f}")
