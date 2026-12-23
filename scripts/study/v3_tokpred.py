"""Task V3: how well does the token identity predict the MISSING experts of a verify window? Offline, from MAAVO_V3_TRACE files.
For every window position and trunk layer: misses = selected experts that were not resident at the start of the pass. Predictors propose experts (resident ones are removed):
 last   routing at the latest earlier occurrence of the same token in this session (prompt or evaluated window position)
 bi     same, for the same (previous token, token) pair; tri: the last three tokens
 vote   experts selected in at least half of the latest 8 occurrences of the token
Prints recall (missed selections covered / missed selections) and precision (proposed experts that are used in the window / proposed), all layers and by layer third."""
import sys
sys.path.insert(0, 'scripts/study')
from v3_trace import *
def run(p):
    prompt = None; toks = np.zeros(140000, np.int64) - 1; hist = {}; bi = {}; tri = {}
    st = {k: np.zeros((40, 4)) for k in ('last', 'bi', 'tri', 'vote', 'last0', 'bi0', 'tri0', 'bi_or_last')}   # columns: missed selections, covered, proposed, proposed and used
    pend = None; kind = None; seen_tok = np.zeros(4); npass = 0; snap = None
    def add(pos, r):   # r [40][8]
        t = int(toks[pos]); hist.setdefault(t, []).append(r); bi[(int(toks[pos-1]) if pos else -1, t)] = r
        tri[(int(toks[pos-2]) if pos > 1 else -1, int(toks[pos-1]) if pos else -1, t)] = r
    for ty, t, w in records(p):
        if ty == 'X': prompt = w[1:]; toks[:len(prompt)] = prompt
        elif ty == 'Q':
            pos0, T = int(w[0]), int(w[1]); r = ids_of(w[2:].reshape(-1, 2)).reshape(T, 40, 8)
            for i in range(T): add(pos0 + i, r[i])
        elif ty == 'W': kind = 'W'; pos0, n = int(w[0]), int(w[1]); toks[pos0:pos0+n] = w[2:2+n]
        elif ty in 'DG': kind = ty
        elif ty == 'B': snap = bits(w)
        elif ty == 'E' and kind == 'W':
            e = w.reshape(-1, 3); r = ids_of(e[:, 1:]).reshape(n, 40, 8) if e[1, 0] == 1 else None
            assert r is not None and (e[:40, 0] == np.arange(40)).all()
            npass += 1; L = np.arange(40)[:, None]
            miss = ~snap[L[None], r]                      # [n][40][8]
            used = np.zeros((40, 256), bool)
            for i in range(n): used[L, r[i]] = True
            for name in st:
                prop = np.zeros((40, 256), bool); m = 1 if name.endswith('0') else n; nm = name.rstrip('0')
                for i in range(m):
                    a, b, c = (int(toks[pos0+i-j]) if pos0+i-j >= 0 else -1 for j in (2, 1, 0))
                    q = []
                    if nm == 'last' and c in hist: q = [hist[c][-1]]
                    elif nm == 'bi' and (b, c) in bi: q = [bi[(b, c)]]
                    elif nm == 'tri' and (a, b, c) in tri: q = [tri[(a, b, c)]]
                    elif nm == 'bi_or_last': q = [bi[(b, c)]] if (b, c) in bi else ([hist[c][-1]] if c in hist else [])
                    elif nm == 'vote' and c in hist:
                        h = hist[c][-8:]; cnt = np.zeros((40, 256), np.int32)
                        for x in h: cnt[L, x] += 1
                        prop |= cnt * 2 >= max(2, len(h))
                    for x in q: prop[L, x] = True
                prop &= ~snap[:40]
                cov = prop[L[None], r] & miss
                s = st[name]; s[:, 0] += miss.sum((0, 2)); s[:, 1] += cov.sum((0, 2)); s[:, 2] += prop.sum(1); s[:, 3] += (prop & used).sum(1)
            for i in range(n):
                seen_tok += (1, int(toks[pos0+i]) in hist, (int(toks[pos0+i-1]), int(toks[pos0+i])) in bi, 0)
            for i in range(n): add(pos0 + i, r[i])
            kind = None
    print(p.split('/')[-1], 'windows', npass, 'positions', int(seen_tok[0]), 'token seen before %.3f, pair %.3f' % (seen_tok[1]/seen_tok[0], seen_tok[2]/seen_tok[0]))
    for k, s in st.items():
        f = lambda q: 'recall %.3f precision %.3f proposed/pass %.1f' % (q[1]/q[0], q[3]/max(1, q[2]), q[2]/npass)
        print('  %-11s all: %s | layers 0-12 r %.3f p %.3f | 13-26 r %.3f p %.3f | 27-39 r %.3f p %.3f' % (k, f(s.sum(0)), *[v for a, b in ((0, 13), (13, 27), (27, 40)) for v in (s[a:b].sum(0)[1]/s[a:b].sum(0)[0], s[a:b].sum(0)[3]/max(1, s[a:b].sum(0)[2]))]))
for p in sys.argv[1:]: run(p)
