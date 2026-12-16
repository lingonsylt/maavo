#!/usr/bin/env python3
"""M7.14: per-pass counter table of the real window kernel from m714_real_batch.sh output.
usage: m714_real_pmc.py <dir with w*_N*/...counter_collection.csv>
Per (N, counter): median over the profiled dispatches. Time: median of End-Start over all dispatches
of all groups (each group is a separate profiled run). FETCH_SIZE / WRITE_SIZE are in KiB (rocprof units)."""
import csv, glob, os, re, statistics as st, sys, collections
d = sys.argv[1]
vals = collections.defaultdict(lambda: collections.defaultdict(list))
dur = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(d, "w*_N*", "*_counter_collection.csv"))):
    n = int(re.search(r"_N(\d+)", f).group(1))
    per = collections.defaultdict(lambda: collections.defaultdict(float))
    t = {}
    for r in csv.DictReader(open(f)):
        k = int(r["Dispatch_Id"])
        per[k][r["Counter_Name"]] += float(r["Counter_Value"])
        t[k] = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1000.0
    for k, cs in per.items():
        for c, v in cs.items():
            vals[n][c].append(v)
    dur[n] += list(t.values())
def m(n, c):
    v = vals[n].get(c)
    return st.median(v) if v else float("nan")
print("| N | dispatches timed | µs per pass (median) | DRAM rd MiB | DRAM wr MiB | rd GB/s | wait % of wave cycles | issue-wait % | VALU insts | LDS bank-conflict cyc |")
print("|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
for n in sorted(vals):
    us = st.median(dur[n]); rd = m(n, "FETCH_SIZE") / 1024; wr = m(n, "WRITE_SIZE") / 1024
    wc = m(n, "SQ_WAVE_CYCLES")
    print(f"| {n} | {len(dur[n])} | {us:,.0f} | {rd:,.0f} | {wr:,.0f} | {rd*1048576/(us*1e-6)/1e9:,.0f} | "
          f"{100*m(n,'SQ_WAIT_ANY')/wc:.1f} | {100*m(n,'SQ_WAIT_INST_ANY')/wc:.2f} | {m(n,'SQ_INSTS_VALU'):,.0f} | {m(n,'SQC_LDS_BANK_CONFLICT'):,.0f} |")
