#!/usr/bin/env python3
"""M7.14: tabulate rocprofv3 counter CSVs of the phase_bench batch (scripts/bench/m714_pmc_batch.sh).
usage: m714_pmc_table.py <outdir> [--reps 100] [--modes 0,1,...]   -> per (N, phase) counters per repetition and derived ratios (markdown)
The k-th phase_bench dispatch of a run is the k-th mode of the spec (the order of --modes)."""
import argparse, csv, glob, os, re, collections
ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--modes", default="0,1,2,3,4,5,6,7,8,9,10,12,13")
a = ap.parse_args()
NAMES = {0: "qkvz", 1: "ssm_out", 2: "qsa q/k/v/idx", 3: "qsa o", 4: "hc down", 5: "hc up+mix", 6: "router", 7: "shared gate/up (T)", 8: "MoE gate/up", 9: "MoE quant hidden (GQ)",
         10: "MoE down (+sh down)", 12: "A0 prep streams", 13: "GDN step"}
modes = [int(x) for x in a.modes.split(",")]
data = collections.defaultdict(dict)   # (N, mode) -> counter -> value per rep
dur = collections.defaultdict(list)
for f in glob.glob(os.path.join(a.outdir, "g*_N*", "*_counter_collection.csv")):
    N = int(re.search(r"_N(\d+)", f).group(1))
    rows = list(csv.DictReader(open(f)))
    disp = sorted({int(r["Dispatch_Id"]) for r in rows})
    for r in rows:
        k = disp.index(int(r["Dispatch_Id"]))
        if k >= len(modes):
            continue
        m = modes[k]
        data[(N, m)][r["Counter_Name"]] = float(r["Counter_Value"]) / a.reps
        dur[(N, m)].append((int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1000.0 / a.reps)
cols = ["us/rep", "VALU", "SALU", "LDS", "SMEM", "FLAT", "VMEM cyc", "wait%", "issue-wait%", "LDS-wait%", "LDS bank cyc", "L2 hit%", "L2 req", "DRAM rd MB", "DRAM wr MB", "DRAM rd GB/s", "TA busy cyc"]
print("| N | phase | " + " | ".join(cols) + " |")
print("|" + "---|" * (len(cols) + 2))
for N in sorted({k[0] for k in data}):
    for m in modes:
        d = data.get((N, m))
        if not d:
            continue
        g = lambda k: d.get(k, float("nan"))
        us = min(dur[(N, m)]) if dur[(N, m)] else float("nan")
        hit = g("GL2C_HIT_sum") / (g("GL2C_HIT_sum") + g("GL2C_MISS_sum")) * 100 if "GL2C_HIT_sum" in d else float("nan")
        v = [us, g("SQ_INSTS_VALU"), g("SQ_INSTS_SALU"), g("SQ_INSTS_LDS"), g("SQ_INSTS_SMEM"), g("SQ_INSTS_FLAT"), g("SQ_INST_CYCLES_VMEM"),
             100 * g("SQ_WAIT_ANY") / g("SQ_WAVE_CYCLES"), 100 * g("SQ_WAIT_INST_ANY") / g("SQ_WAVE_CYCLES"), 100 * g("SQ_WAIT_INST_LDS") / g("SQ_WAVE_CYCLES"),
             g("SQC_LDS_BANK_CONFLICT"), hit, g("GL2C_HIT_sum") + g("GL2C_MISS_sum"), g("FETCH_SIZE") / 1024.0, g("WRITE_SIZE") / 1024.0, g("FETCH_SIZE") * 1024.0 / us / 1000.0, g("TA_BUSY_avr")]
        def fmt(x):
            if x != x: return "n/a"
            return f"{x:.0f}" if abs(x) >= 100 else f"{x:.2f}"
        print(f"| {N} | {NAMES.get(m, m)} | " + " | ".join(fmt(x) for x in v) + " |")
print("\nRaw per-repetition values of every counter:")
for (N, m), d in sorted(data.items()):
    print(f"N={N} mode {m} {NAMES.get(m, m)}: " + ", ".join(f"{k}={v:.4g}" for k, v in sorted(d.items())))
