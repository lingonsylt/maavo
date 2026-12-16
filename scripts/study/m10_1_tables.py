#!/usr/bin/env python3
"""M10.1: tables of the report from the study outputs: miss stall per pass and per-session rates with it (design 2.8 formula: stall = (misses per pass - N * misses per token of C=1 at 189 slots) * 61 us),
and the 4.3 hit-rate column. Usage: m10_1_tables.py ROUTES_W1.json ROUTES_W2.json E.json   (E.json: {"1": E(1), "2": E(2), "3": E(3)})"""
import json, sys
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import m10_1_model as M
r1 = json.load(open(sys.argv[1])); r2 = json.load(open(sys.argv[2])); E = {0: 1.0, **{int(k): v for k, v in json.load(open(sys.argv[3])).items()}}
single = {int(n): v for n, v in r1['same_seq_union'].items()}; cross = {int(C): {int(w): v[0] for w, v in d.items()} for C, d in r1['cross_union'].items()}
base = r1['sim']['189/1']['miss_per_tok']
print(f'baseline misses per token, C=1 at 189 slots: {base:.3f}')
print('| case | slots | misses per pass | extra vs N x baseline | stall ms | per session without stall | with stall |')
for (C, k, slots) in ((2, 1, 162), (2, 1, 189), (4, 0, 162), (4, 0, 153), (4, 0, 141), (4, 0, 140), (4, 0, 130), (4, 1, 162), (3, 0, 162)):
    w = k + 1; N = C * w
    src = r1 if w == 1 else r2
    mp = src['sim'][f'{slots}/{C}']['miss_per_pass']
    stall = max(0.0, mp - N * base) * 0.061
    bw = [M.case(M.T32, C, k, E, cross, single, b) for b in (False, True)]
    s0 = [x[1] for x in bw]; s1 = [E[k] / (x[0] + stall) * 1000 for x in bw]
    print(f'| C={C} k={k} (N={N}) | {slots} | {mp:.2f} | {mp - N * base:.2f} | {stall:.2f} | {s0[0]:.1f} to {s0[1]:.1f} | {s1[0]:.1f} to {s1[1]:.1f} |')
print('\n4.3 hit % (C = number of sessions; nearest simulated slot count, linear interpolation between the simulated points):')
pts = lambda C: sorted((int(k.split('/')[0]), v['hit_pct']) for k, v in r1['sim'].items() if k.endswith(f'/{C}'))
def interp(C, s):
    p = pts(C)
    for (a, ha), (b, hb) in zip(p, p[1:]):
        if a <= s <= b: return ha + (hb - ha) * (s - a) / (b - a)
    return None
for name, C, s in (('C=1 32K', 1, 182.9), ('C=1 128K', 1, 162.0), ('C=2 2x58K', 2, 162.4), ('C=4 4x32K', 4, 153.5), ('C=4 4x58K all resident', 4, 132.0), ('C=4 idxraw host-only', 4, 141.2),
                   ('C=4 block-tiered, design 2048-block cache', 4, 163.3), ('C=4 block-tiered, 4096-block cache', 4, 159.3)):
    h = interp(C, s)
    print(f'{name:45s} slots {s:6.1f}  hit {h:.2f} %' if h else f'{name} out of range')
