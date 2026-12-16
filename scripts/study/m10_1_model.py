#!/usr/bin/env python3
"""M10.1: the design's throughput model (docs/design/m10_concurrency.md 2.6 / appendix B.1) re-run with the design's inputs ('old') and with M10.1's measured inputs ('new').
round = T(N) + m * dU + draft ; per session = E(k) / round ; aggregate = C * E(k) / round ; N > 4: T(4) + (N-4) d.
Best case (m low, d = T4 - T3, draft = one session's draft), worst case (m high, d = T2 - T1, draft = C x one draft). dU = U_cross(C, w = k+1) - U_single(N = C*w).
Usage: m10_1_model.py ROUTES.json ACCEPT.json[or -]   (new inputs from the route study and from the acceptance study)."""
import json, sys
T32 = [10.209, 13.905, 17.373, 19.716]; T4K = [9.896, 13.411, 16.701, 18.782]
DRAFT = {0: 0.0, 1: 0.7035, 2: 1.209, 3: 1.7235}
E_T0 = {0: 1.0, 1: 1.7895, 2: 2.2990, 3: 2.7155}; E_T07 = {0: 1.0, 1: 1.7494, 2: 2.3180, 3: 2.5330}
M_LO, M_HI = 0.1106, 0.320
OLD_CROSS = {2: {1: 15.02, 2: 21.64, 3: 27.32, 4: 32.05}, 3: {1: 21.39, 2: 30.68, 3: 38.54, 4: 44.40}, 4: {1: 27.09, 2: 38.56, 3: 47.68, 4: 55.83}}
OLD_SINGLE = {1: 8.00, 2: 11.73, 3: 14.87, 4: 17.60, 5: 19.88, 6: 22.14, 7: 24.32, 8: 26.10,
              9: 27.84, 10: 29.51, 11: 31.13, 12: 32.62}   # 9..12: not in the design table; M10.1 recomputation on the same corpus (bench/results/m10.1/corpus_unions.json)

def tpass(T, N, d):
    return T[N - 1] if N <= 4 else T[3] + (N - 4) * d

def case(T, C, k, E, cross, single, best):
    w = k + 1; N = C * w
    d = (T[3] - T[2]) if best else (T[1] - T[0])
    du = max(0.0, cross[C][w] - single[N]) if C > 1 else 0.0
    m = M_LO if best else M_HI
    draft = DRAFT[k] if best else C * DRAFT[k]
    rnd = tpass(T, N, d) + m * du + draft
    return rnd, E[k] / rnd * 1000, C * E[k] / rnd * 1000, du

def table(T, E, cross, single, cases):
    rows = []
    for C, k in cases:
        b = case(T, C, k, E, cross, single, True); w = case(T, C, k, E, cross, single, False)
        ts = max(E[kk] / (tpass(T, kk + 1, 0) + DRAFT[kk]) for kk in range(0, 4) if kk + 1 <= 4) * 1000 / C
        rows.append((C, k, C * (k + 1), b[0], w[0], w[1], b[1], w[2], b[2], ts, w[1] / ts, b[1] / ts, b[3], w[3]))
    return rows

CASES = [(1, 3), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (4, 0), (4, 1), (4, 2)]

def show(title, rows):
    print(title)
    print(' C k  N  round ms        per session       aggregate        time-slice/session  ratio        dU(best,worst)')
    for r in rows:
        C, k, N, rb, rw, sw, sb, aw, ab, ts, qw, qb, dub, duw = r
        print(f'{C:2d} {k} {N:2d}  {rb:5.2f} to {rw:5.2f}  {sw:6.1f} to {sb:6.1f}  {aw:6.1f} to {ab:6.1f}   {ts:6.1f}   {qw:.2f} to {qb:.2f}   {dub:.2f}')

if __name__ == '__main__':
    for nm, T in (('32K', T32), ('4K', T4K)):
        show(f'OLD inputs, depth {nm}, T0', table(T, E_T0, OLD_CROSS, OLD_SINGLE, CASES))
    if len(sys.argv) > 1:
        r = json.load(open(sys.argv[1]))
        single = {int(n): v for n, v in r['same_seq_union'].items()}
        cross = {int(C): {int(w): v[0] for w, v in d.items()} for C, d in r['cross_union'].items()}
        show('NEW unions (real traffic), depth 32K, T0 E(k)', table(T32, E_T0, cross, single, CASES))
        if len(sys.argv) > 2 and sys.argv[2] != '-':
            a = json.load(open(sys.argv[2])); E = {0: 1.0, **{int(k): v for k, v in a.items()}}
            show('NEW unions, NEW E(k) at T=1.0, depth 32K', table(T32, E, cross, single, CASES))
        show('OLD unions, T0.7 E(k), depth 32K (reference)', table(T32, E_T07, OLD_CROSS, OLD_SINGLE, CASES))
