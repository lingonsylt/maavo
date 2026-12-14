#!/usr/bin/env python3
"""M3.9: summarise scripts/bench/m3_9_pb.sh output. usage: m3_9_tab.py <outdir> <variant>... [--mode M]
Per mode and N: median over repeats of the per-repetition median (us), and the min..max range of the repeat medians (noise)."""
import sys, re, glob, statistics, collections
out = sys.argv[1]; variants = [a for a in sys.argv[2:] if not a.startswith('--')]
pat = re.compile(r'phase_bench mode=(\d+) N=(\d+) reps=\d+ hot=(\d+) U=(\d+) flush_mb=(\d+): n=\d+ us per repetition: min ([\d.]+) p25 [\d.]+ median ([\d.]+)')
data = collections.defaultdict(list)   # (variant, mode, N, flush) -> [median per repeat]
for v in variants:
    for f in sorted(glob.glob(f'{out}/pb_{v}_N*_r*.txt')):
        for line in open(f):
            m = pat.search(line)
            if m:
                mode, n, hot, U, fl, mn, med = int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), float(m[6]), float(m[7])
                data[(v, mode, n, fl)].append(med)
modes = sorted({k[1] for k in data}); names = {0:'qkvz',1:'ssm_out',2:'qsa_qkv',3:'qsa_o',4:'hc_down',5:'hc_up',6:'router',7:'sh_gate_up',8:'moe_gate_up',9:'gq',10:'moe_down',12:'A0'}
for fl in sorted({k[3] for k in data}):
    print(f'\n## {"cold" if fl == 0 else "flush %d MiB" % fl}: median of repeat medians [range of repeat medians] us')
    print('| mode | variant | ' + ' | '.join(f'N={n}' for n in (1,2,3,4)) + ' |'); print('|---|---|' + '--:|' * 4)
    for mode in modes:
        for v in variants:
            cells = []
            for n in (1,2,3,4):
                x = data.get((v, mode, n, fl))
                cells.append(f'{statistics.median(x):.2f} [{min(x):.2f}..{max(x):.2f}] (r={len(x)})' if x else '-')
            print(f'| {mode} {names.get(mode,"")} | {v} | ' + ' | '.join(cells) + ' |')
