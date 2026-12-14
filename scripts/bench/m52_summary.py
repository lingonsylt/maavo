#!/usr/bin/env python3
"""M5.2 summary: tables from bench/results/m5.2/{v8192,full}/*.txt (maavo-run --spec) and study_{v8192,full}/*.txt (maavo-run --mtp-study),
compared with the CPU study of M5.1 (bench/results/m5.1/ud-iq2_xxs/gen_*.json)."""
import json, re, sys, os
from collections import defaultdict
R = 'bench/results/m5.2'
TYPES = {'chat': ['chat_1', 'chat_2', 'chat_3'], 'code': ['code_1', 'code_2', 'code_3'], 'math': ['math_1', 'math_2', 'math_3'], 'multilingual': ['ml_de', 'ml_zh', 'ml_sv']}

def parse_spec(path):
    out = {'plain': None, 'spec': {}}
    for line in open(path):
        m = re.match(r'plain\s*: (\d+) tokens, decode tok/s median ([\d.]+)', line)
        if m: out['plain'] = (int(m.group(1)), float(m.group(2)))
        m = re.match(r'spec (\S+)\s*: decode tok/s median ([\d.]+) .*speed-up ([\d.]+); rounds (\d+), tokens/round ([\d.]+).* draft ([\d.]+) ms \+ verify ([\d.]+) ms', line)
        if m:
            cur = out['spec'][m.group(1)] = dict(tps=float(m.group(2)), speedup=float(m.group(3)), rounds=int(m.group(4)), tpr=float(m.group(5)), draft=float(m.group(6)), verify=float(m.group(7)), acc={}, rk={}, draft_shape={}, verify_n={})
            last = cur
            continue
        m = re.search(r'j=1 (\d+)/(\d+)\s+j=2 (\d+)/(\d+)\s+j=3 (\d+)/(\d+)\s+rounds per k: k1 (\d+) k2 (\d+) k3 (\d+)', line)
        if m:
            g = list(map(int, m.groups()))
            last['acc'] = {1: (g[0], g[1]), 2: (g[2], g[3]), 3: (g[4], g[5])}
            last['rk'] = {1: g[6], 2: g[7], 3: g[8]}
        m = re.search(r'draft ncatch=(\d+) nd=(\d+): ([\d.]+) ms mean over (\d+) calls', line)
        if m: last['draft_shape'][(int(m.group(1)), int(m.group(2)))] = (float(m.group(3)), int(m.group(4)))
        m = re.search(r'verify N=(\d+): ([\d.]+) ms mean over (\d+) passes', line)
        if m: last['verify_n'][int(m.group(1))] = (float(m.group(2)), int(m.group(3)))
    return out

def mean(v): return sum(v) / len(v) if v else float('nan')

def spec_tables(tag):
    d = os.path.join(R, tag)
    if not os.path.isdir(d): print(f'(no results for {tag})'); return
    res = {n: parse_spec(os.path.join(d, n + '.txt')) for t in TYPES.values() for n in t if os.path.exists(os.path.join(d, n + '.txt'))}
    print(f'\n### tok/s, plain vs speculative ({tag}); per prompt, median of 3 runs of 256 generated tokens (decode only)\n')
    print('| prompt | plain | k=1 | k=2 | k=3 | adaptive | best fixed speed-up |')
    print('|---|---|---|---|---|---|---|')
    for t, names in TYPES.items():
        for n in names:
            if n not in res: continue
            r = res[n]; s = r['spec']
            best = max(s[k]['speedup'] for k in ('1', '2', '3') if k in s)
            print(f"| {n} | {r['plain'][1]:.2f} | " + ' | '.join(f"{s[k]['tps']:.2f} ({s[k]['speedup']:.3f})" if k in s else '-' for k in ('1', '2', '3', 'a')) + f' | {best:.3f} |')
    print(f'\n### per task type ({tag}): mean over the 3 prompts of the median tok/s (speed-up = ratio of the means)\n')
    print('| type | plain | k=1 | k=2 | k=3 | adaptive |')
    print('|---|---|---|---|---|---|')
    for t, names in TYPES.items():
        names = [n for n in names if n in res]
        if not names: continue
        p = mean([res[n]['plain'][1] for n in names])
        cells = []
        for k in ('1', '2', '3', 'a'):
            v = mean([res[n]['spec'][k]['tps'] for n in names if k in res[n]['spec']])
            cells.append(f'{v:.2f} ({v / p:.3f}x)')
        print(f'| {t} | {p:.2f} | ' + ' | '.join(cells) + ' |')
    print(f'\n### acceptance per draft position in the speculative loop ({tag}), accepted / reached summed over the 3 timed runs of the 3 prompts of a type, fixed k=3 runs\n')
    print('| type | j=1 | j=2 | j=3 | tokens per round (k=3) |')
    print('|---|---|---|---|---|')
    for t, names in TYPES.items():
        a = defaultdict(lambda: [0, 0]); tpr = []
        for n in names:
            if n not in res or '3' not in res[n]['spec']: continue
            for j, (x, y) in res[n]['spec']['3']['acc'].items(): a[j][0] += x; a[j][1] += y
            tpr.append(res[n]['spec']['3']['tpr'])
        if a: print(f'| {t} | ' + ' | '.join(f'{a[j][0] / a[j][1]:.3f} ({a[j][0]}/{a[j][1]})' for j in (1, 2, 3)) + f' | {mean(tpr):.3f} |')
    # costs
    dsh = defaultdict(lambda: [0.0, 0]); vn = defaultdict(lambda: [0.0, 0])
    for r in res.values():
        for k, s in r['spec'].items():
            if k == 'a': continue
            for key, (m, c) in s['draft_shape'].items(): dsh[key][0] += m * c; dsh[key][1] += c
            for key, (m, c) in s['verify_n'].items(): vn[key][0] += m * c; vn[key][1] += c
    print(f'\n### measured costs ({tag}), host wall time, fixed-k runs of all prompts\n')
    print('| call | mean ms | calls |'); print('|---|---|---|')
    for key in sorted(dsh): print(f'| MTP draft ncatch={key[0]}, nd={key[1]} | {dsh[key][0] / dsh[key][1]:.3f} | {dsh[key][1]} |')
    for key in sorted(vn): print(f'| verify window N={key} | {vn[key][0] / vn[key][1]:.3f} | {vn[key][1]} |')

def study_tables():
    cpu = {}
    for t, names in TYPES.items():
        for n in names:
            p = f'bench/results/m5.1/ud-iq2_xxs/gen_{n}.json'
            if os.path.exists(p):
                j = json.load(open(p))
                cpu[n] = {h['V']: h['hist_accepted_leading'] for h in j['heads']}
    def e_of(hist, k, cap=True):
        tot = sum(hist)
        return 1 + sum(min(l, k) * c for l, c in enumerate(hist)) / tot
    print('\n### teacher-forced acceptance on the M5.1 greedy sequences: GPU draft (this task) vs CPU reference (M5.1), E[accepted+1] by k\n')
    print('| type | head | CPU F32 k=1/2/3 | GPU k=1/2/3 | positions CPU / GPU |')
    print('|---|---|---|---|---|')
    for t, names in TYPES.items():
        for tag, V in (('v8192', 8192), ('full', 248320)):
            d = os.path.join(R, 'study_' + tag)
            hg = [0, 0, 0, 0]; hc = [0] * 5; ok = True
            for n in names:
                p = os.path.join(d, n + '.txt')
                if not os.path.exists(p) or n not in cpu: ok = False; continue
                m = re.search(r'L=0 (\d+)  L=1 (\d+)  L=2 (\d+)  L=3 (\d+)', open(p).read())
                if not m: ok = False; continue
                for i in range(4): hg[i] += int(m.group(i + 1))
                for i in range(5): hc[i] += cpu[n][V][i]
            if not ok and sum(hg) == 0: continue
            hc3 = hc[:3] + [hc[3] + hc[4]]
            print(f"| {t} | {'V=8192' if V == 8192 else 'full'} | " + '/'.join(f'{e_of(hc3, k):.3f}' for k in (1, 2, 3)) + ' | ' + '/'.join(f'{e_of(hg, k):.3f}' for k in (1, 2, 3)) + f' | {sum(hc3)} / {sum(hg)} |')

if __name__ == '__main__':
    for tag in ('v8192', 'v16384', 'v32768', 'full'): spec_tables(tag)
    study_tables()
