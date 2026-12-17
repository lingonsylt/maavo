#!/usr/bin/env python3
"""M6.7: per-kernel means of rocprofv3 --pmc counters (pmc_counter_collection.csv of one or more runs).
usage: m67_pmc_table.py <csv>... ; prints kernel, dispatches, and the per-dispatch mean of each counter, plus derived:
occupancy = SQ_WAVE_CYCLES / SQ_BUSY_CYCLES (waves resident per busy SIMD... per SE aggregate as the counters report), VALU and LDS instructions per wave."""
import csv, sys, collections
acc = collections.defaultdict(lambda: collections.defaultdict(float))
disp = collections.defaultdict(set)
for f in sys.argv[1:]:
    for r in csv.DictReader(open(f)):
        k = r['Kernel_Name']; c = r['Counter_Name']
        acc[k][c] += float(r['Counter_Value']); disp[k].add((f, r['Dispatch_Id']))
for k in sorted(acc):
    n = len(disp[k]); d = {c: v / n for c, v in acc[k].items()}
    s = ' '.join(f"{c}={v:.4g}" for c, v in sorted(d.items()))
    extra = ''
    if 'SQ_WAVE_CYCLES' in d and 'SQ_BUSY_CYCLES' in d and d['SQ_BUSY_CYCLES']: extra += f" waves/busy={d['SQ_WAVE_CYCLES'] / d['SQ_BUSY_CYCLES']:.2f}"
    if 'SQC_LDS_BANK_CONFLICT' in d and 'SQC_LDS_IDX_ACTIVE' in d and d['SQC_LDS_IDX_ACTIVE']: extra += f" lds_conflict/active={d['SQC_LDS_BANK_CONFLICT'] / d['SQC_LDS_IDX_ACTIVE']:.3f}"
    print(f"{k[:40]:40s} n={n} {s}{extra}")
