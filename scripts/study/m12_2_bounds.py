#!/usr/bin/env python3
"""M12.2: speed bounds per design, from measured inputs (constants below, sources in the report) and the cache simulation.
usage: m12_2_bounds.py bench/results/m12.2   (reads sim_corpus.tsv, sim_agent.tsv, corpus.u8, corpus.parts)"""
import sys, csv, math
import numpy as np
D = sys.argv[1]
# measured per decode round: ms, missed selections, mean draft length k; per missed selection: us (low and high fit); m12_2_fit.py
SET = {'desktop': dict(T=20.404, miss=78.20, k=1.725, b=(39.3, 58.2), bud='119', wg=60 / 52),
       'headless': dict(T=15.826, miss=12.94, k=1.498, b=(49.5, 49.5), bud='188', wg=1.0)}
GU, DN = (1674.4, 2118.8), (1464.2, 1871.2)      # MoE phases, us per pass at N=2, N=3, 60 workgroups, 160 slots (almost no misses), m7.21c/phase_160.log
ELAST = (1 - (2035.2 + 1895.4) / (2314.9 + 2228.2)) / (1 - 909312 / 1703936)   # time saved per size saved, UD-IQ2_XXS (M3.8) against UD-IQ4_XS (M7.7), N=3, all hits
CAL = math.log((47.66 / 2.696) / (78.25 / 2.725))                              # measured log ratio of misses per token, 143 against 119 slots
sim = {}
for t in ('corpus', 'agent'):
    for r in csv.DictReader(open(f'{D}/sim_{t}.tsv'), delimiter='\t'):
        sim[t, r['name'], r['budget'], r['small'], r['nbig']] = (float(r['miss_per_eval']), float(r['avg_size']))
cal = {t: CAL / math.log(sim[t, 'a uniform', '119', '0.8125', '0'][0] / sim[t, 'a uniform', '119', '1.0000', '0'][0]) for t in ('corpus', 'agent')}
print(f'elasticity of the expert phases {ELAST:.3f}; measured miss ratio 143/119 slots {math.exp(CAL):.3f}; calibration exponents {cal}')
def expert_ms(s):
    f = s['k'] - 1
    return ((GU[0] + f * (GU[1] - GU[0])) * s['wg'] / 1e3, (DN[0] + f * (DN[1] - DN[0])) * s['wg'] / 1e3)
def gain(T, saved): return 100 * (T / (T - saved) - 1)
print('\n| setting | design | mean size | misses left, simulated (corpus / agent) | low % | high % |\n|---|---|--:|--:|--:|--:|')
for n, s in SET.items():
    E = sum(expert_ms(s)); lo_S, hi_S = (s['miss'] * b / 1e3 for b in s['b'])
    rows = [('a uniform', f'{r:.4f}', '0', 'a uniform') for r in (.95, .924, .9, .85, .827, .8125, .75, .65, .5337)]
    rows += [(c, r, k, 'a uniform, held-out seeding' if 'held' in c else 'a uniform') for c in ('c1 cold small, held-out', 'c2 hot small, held-out') for r in ('0.8125', '0.5337') for k in ('64', '128', '192')]
    for name, r, k, base in rows:
        q = {t: sim[t, name, s['bud'], r, k][0] / sim[t, base, s['bud'], '1.0000', '0'][0] for t in ('corpus', 'agent')}
        size = sim['corpus', name, s['bud'], r, k][1]
        lo = lo_S * (1 - max(q.values()))                                                  # simulated ratio, low miss cost, no faster hit compute (as measured with UD-IQ3_XXS)
        hi = hi_S * (1 - min(q[t] ** cal[t] if q[t] > 0 else 0 for t in q)) + E * ELAST * (1 - size)   # ratio stretched to the measured one, high miss cost, UD-IQ2_XXS elasticity
        print(f"| {n} | {name}{'' if k == '0' else f', {k} full' if 'c1' in name else f', {k} small'} at {r} | {size:.4f} | {q['corpus']:.3f} / {q['agent']:.3f} | {gain(s['T'], lo):+.1f} | {gain(s['T'], hi):+.1f} |")
    gu, dn = expert_ms(s)
    print(f"| {n} | every miss gone, nothing else | | 0 | {gain(s['T'], lo_S):+.1f} | {gain(s['T'], hi_S):+.1f} |")
    ar = .312 * gu + .111 * dn
    print(f"| {n} | b: expert arithmetic and LDS waits free ({ar:.3f} ms) | 1 | 1 | 0 | {gain(s['T'], ar):+.1f} |")
    print(f"| {n} | experts cost nothing at all (no miss, no compute; {E:.3f} ms) | 0 | 0 | | {gain(s['T'], hi_S + E):+.1f} |")
    q8 = (1542.6 + 525.1 + 802.3 + 697.5 + 551.6 + 709.2) / 1e3 * s['wg']; f = 1 - 6.5625 / 8.5     # N=3 phases with Q8_0 weights
    el = (1 - (1044.7 + 337.1 + 455.3 + 502.3) / (1223.7 + 415.4 + 467.2 + 526.4)) / f
    print(f"| {n} | d: Q8_0 dense to Q6_K, N=3 phases {q8:.3f} ms | | | {gain(s['T'], q8 * f * el):+.1f} (elasticity {el:.2f}) | {gain(s['T'], q8 * f):+.1f} |")
P = [tuple(map(int, l.split())) for l in open(f'{D}/corpus.parts')]
A = np.fromfile(f'{D}/corpus.u8', np.uint8).reshape(-1, 40, 8)
cnt = np.stack([[np.bincount(A[a:b, l].ravel(), minlength=256) for l in range(40)] for a, b in P]).astype(float)   # part, layer, expert
print('\n| experts called hot | share of selections, oracle | share, hotness from the other domains (mean over the 6 domains) |\n|--:|--:|--:|')
tot = cnt.sum(0)
for k in (64, 128, 192):
    o = np.sort(tot, 1)[:, ::-1][:, :k].sum() / tot.sum(); h = []
    for p in range(len(P)):
        top = np.argsort(-(tot - cnt[p]), 1, 'stable')[:, :k]; h.append(np.take_along_axis(cnt[p], top, 1).sum() / cnt[p].sum())
    print(f'| {k} | {o:.4f} | {np.mean(h):.4f} (lowest {min(h):.4f}) |')
copy, hid = .0599, 4.27
print('\nprefill, 17,881 tokens on the desktop: measured 5245.4 ms; at the headless 16K rate it would take %.1f ms' % (17881 / 4629.8 * 1e3))
ex = 5245.4 - 17881 / 4629.8 * 1e3; now = 164 * copy - hid
for r, miss in ((.95, 256 - (119 / .95 - 24)), (.924, 256 - (119 / .924 - 24)), (.9, 256 - (119 / .9 - 24)), (.8125, 137), (.5337, max(0, 256 - (119 / .5337 - 24)))):
    v = max(0, miss * copy * r - hid); sv = ex * (1 - v / now)
    print(f'  r {r}: {miss:.0f} staged, visible copy {v:.2f} instead of {now:.2f} ms per layer and chunk, {sv:.0f} ms saved, {gain(5245.4, sv):+.1f} %')
hv = (92 * copy - hid) * 160; print(f'headless 16K: visible copy {hv:.0f} ms of {16384 / 4629.8 * 1e3:.0f}: at most {gain(16384 / 4629.8 * 1e3, hv):+.1f} %')
