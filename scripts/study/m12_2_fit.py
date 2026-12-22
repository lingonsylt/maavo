#!/usr/bin/env python3
"""M12.2: splits the GPU wait of a decode round into hit work and expert misses, from server timing lines.
Model per request: dec_win_wait_ms = rounds*a + drafted*c + missed_selections*b  (least squares, relative weights 1/rounds).
A round with k drafts is a window of N=k+1 tokens, so the hit-only pass costs a + c*k.
usage: m12_2_fit.py <results root>   (main checkout's bench/results, read only)"""
import re, sys, glob, collections
import numpy as np
R = sys.argv[1]
F = lambda s, k: float(re.search(r'\b%s=([\d.]+)' % k, s).group(1))

def load(pats, mintok=100):
    out = []
    for p in pats:
        for f in sorted(glob.glob(R + '/' + p)):
            for l in open(f, errors='replace'):
                if ' timing req_total' not in l or 'dec_rounds=' not in l: continue
                r, d, sel, hit = F(l, 'dec_rounds'), F(l, 'dec_drafted'), F(l, 'dec_expert_selections'), F(l, 'dec_expert_hits')
                if r < 40: continue
                out.append((r, d, sel, sel - hit, F(l, 'dec_win_wait_ms'), F(l, 'dec_draft_ms'), F(l, 'decode'), F(l, 'cache_slots'), F(l, 'dec_accepted'), F(l, 'dec_verify_ms')))
    return np.array(out)

def fit(a, name, depth=None):
    r, d, sel, mis, w = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    X = np.stack([np.ones_like(r), d / r, mis / r], 1); y = w / r
    co, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ co; s2 = (res @ res) / (len(y) - 3); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    k = d.sum() / r.sum(); m = mis.sum() / r.sum(); W = w.sum() / r.sum()
    print(f'{name}: requests {len(y)}, slots {int(a[:,7].min())}..{int(a[:,7].max())}, mean k {k:.3f}, selection hit rate {1-mis.sum()/sel.sum():.4f}, '
          f'missed selections/round {m:.2f} (range {(mis/r).min():.1f}..{(mis/r).max():.1f})')
    print(f'    wait/round {W:.3f} ms, draft/round {a[:,5].sum()/r.sum():.3f}, decode/round {a[:,6].sum()/r.sum():.3f}, tokens/round {(a[:,8]+r).sum()/r.sum():.3f}')
    print(f'    fit: a {co[0]:.3f}±{se[0]:.3f}  c {co[1]:.3f}±{se[1]:.3f} ms per draft  b {co[2]*1000:.1f}±{se[2]*1000:.1f} us per missed selection; residual sd {np.sqrt(s2):.3f} ms')
    print(f'    at the mean: miss stall {co[2]*m:.3f} ms/round = {100*co[2]*m/(a[:,6].sum()/r.sum()):.1f} % of the round; hit-only wait {W-co[2]*m:.3f} ms')
    return co

iq4 = load(['m7.21c/q_*_iq4.log', 'm7.21b/c_*_static*.log', 'm7.21b/g_1_final.log'])
iq3 = load(['m7.21c/q_*_iq3.log'])
hl = load(['m11.3b/ab/*.log', 'm11.3b/control_main/*.log', 'm11.3b/server_ud/live.log', 'm11.3b/server_ud/parked.log', 'm11.3b/server_ud/spilled.log', 'm11.3b/server_ud/spec.log'])
for n, a in (('desktop 52 wg, UD-IQ4_XS', iq4), ('desktop 52 wg, UD-IQ3_XXS', iq3), ('headless 60 wg, UD-IQ4_XS', hl)):
    if len(a) < 6: print(n, 'only', len(a), 'requests'); continue
    fit(a, n)
# the paired comparison only (same prompts, same lock hold)
q4 = load(['m7.21c/q_*_iq4.log'])
c4, c3 = fit(q4, 'm7.21c only, IQ4'), fit(iq3, 'm7.21c only, IQ3')
sh = lambda a: a[a[:, 7] >= (119 if a[:, 7].max() < 130 else 143)]
fit(sh(q4), 'm7.21c short prompts, IQ4'); fit(sh(iq3), 'm7.21c short prompts, IQ3')
