#!/usr/bin/env python3
"""M10.1 item 3: acceptance per draft length from the spec_* counters of the server's "[req N] timing" lines (MAAVO_M101_SPECSTATS=1).
Usage: m10_1_accept.py DIR LABEL...   (DIR/LABEL.server.log, DIR/LABEL_s1.jsonl). Prints per label, per agent and overall: rounds, tokens per round, conditional acceptance per draft position,
tokens per round per draft length k (1 + mean accepted drafts of the rounds with that k), with a bootstrap-free spread over the requests (min/max of per-request tokens per round)."""
import re, sys, json, collections

def parse(dirn, label):
    log = open(f'{dirn}/{label}.server.log', errors='replace').read().splitlines()
    rows = [json.loads(l) for l in open(f'{dirn}/{label}_s1.jsonl')]
    by = {(r['usage']['prompt_tokens'], r['usage']['completion_tokens']): r for r in rows if r.get('usage')}
    reqs = {}
    for ln in log:
        m = re.match(r'\[req (\d+)\] POST \S+ stream=\d prompt=(\d+) \(reused (\d+)\) gen=(\d+)', ln)
        if m: reqs[int(m.group(1))] = dict(prompt=int(m.group(2)), gen=int(m.group(4)))
        m = re.match(r'\[req (\d+)\] timing (.*)', ln)
        if m and int(m.group(1)) in reqs:
            reqs[int(m.group(1))]['t'] = {k: float(v) for k, v in re.findall(r'(\w+)=([-0-9.e+]+)', m.group(2))}
    out = []
    for rid, r in reqs.items():
        t = r.get('t', {})
        if 'spec_committed' not in t or t.get('dec_rounds', 0) == 0: continue
        r['agent'] = by.get((r['prompt'], r['gen']), {}).get('agent', -1); r['id'] = rid
        out.append(r)
    return out

def agg(rs):
    A = collections.Counter()
    for r in rs:
        t = r['t']
        for k in ('dec_rounds', 'spec_committed'): A[k] += t[k]
        for j in (1, 2, 3):
            A[f'r{j}'] += t[f'spec_reached{j}']; A[f'a{j}'] += t[f'spec_accepted{j}']
        for kk in (1, 2, 3):
            for m in range(kk + 1): A[f'h{kk}_{m}'] += t[f'spec_h{kk}_{m}']
    return A

def show(name, rs):
    if not rs: return
    A = agg(rs)
    per_req = [r['t']['spec_committed'] / r['t']['dec_rounds'] for r in rs]
    s = f'{name:10s} requests {len(rs):3d} rounds {int(A["dec_rounds"]):5d} tokens/round {A["spec_committed"]/A["dec_rounds"]:.4f} (per-request min {min(per_req):.3f} max {max(per_req):.3f}) '
    s += 'a_j (accepted/reached): ' + ' '.join(f'{A[f"a{j}"]/A[f"r{j}"]:.4f}' if A[f'r{j}'] else 'n/a' for j in (1, 2, 3))
    print(s)
    for kk in (1, 2, 3):
        n = sum(A[f'h{kk}_{m}'] for m in range(kk + 1))
        if n:
            mu = sum(m*A[f"h{kk}_{m}"] for m in range(kk+1))/n; sd = (sum((m-mu)**2*A[f"h{kk}_{m}"] for m in range(kk+1))/n) ** 0.5
            print(f'     k={kk}: rounds {int(n):5d} tokens/round {1 + mu:.4f} +- {sd/n**0.5:.4f} (1 s.e., rounds treated as independent)  accepted-count histogram ' + ' '.join(f'{int(A[f"h{kk}_{m}"])}' for m in range(kk + 1)))

if __name__ == '__main__':
    d = sys.argv[1]
    for lab in sys.argv[2:]:
        rs = parse(d, lab)
        print(f'== {lab}')
        show('all', rs)
        for ag in sorted({r['agent'] for r in rs}): show(f'agent {ag}', [r for r in rs if r['agent'] == ag])
