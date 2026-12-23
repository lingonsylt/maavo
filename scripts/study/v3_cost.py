"""Task V3: paired analysis of `maavo-long --mode v3` arms. v3_cost.py BASE.txt ARM.txt ...  Per-window differences ARM - BASE with block bootstrap 95% intervals (blocks of 20 windows)."""
import sys, numpy as np
def load(p):
    W = []; D = []; prev = 0; last = 0.0
    for l in open(p):
        f = l.split()
        if f[0] == 'G': last = 0.0; continue
        if f[0] == 'W': W.append((int(f[1]), float(f[2]), int(f[3]), int(f[4]), int(f[7]) - prev, last)); prev = int(f[7]); last = 0.0
        elif f[0] == 'D': D.append(float(f[2])); last = float(f[2])
    return np.array(W), np.array(D)
def ci(x, rng=np.random.default_rng(1)):
    b = 20; n = len(x) // b
    if n < 2: return x.mean(), np.nan, np.nan
    m = np.array([x[i*b:(i+1)*b].mean() for i in range(n)]); r = m[rng.integers(0, n, (4000, n))].mean(1)
    return x.mean(), np.percentile(r, 2.5), np.percentile(r, 97.5)
if __name__ == '__main__':
    B, BD = load(sys.argv[1])
    print('base', sys.argv[1].split('/')[-1], 'windows', len(B), 'verify ms %.3f draft ms %.3f distinct misses %.1f refills %.1f' % (B[:, 1].mean(), BD.mean(), B[:, 3].mean(), B[:, 4].mean()))
    for p in sys.argv[2:]:
        A, AD = load(p); assert len(A) == len(B) and (A[:, 2] == B[:, 2]).all()
        d = A[:, 1] - B[:, 1]; dm = A[:, 3] - B[:, 3]
        print('%s: verify %+.3f [%+.3f, %+.3f] ms, draft %+.3f [%+.3f, %+.3f], both %+.3f [%+.3f, %+.3f], distinct misses %.1f (%+.1f), refills %.1f' % (p.split('/')[-1], *ci(d), *ci(A[:, 5] - B[:, 5]), *ci(d + A[:, 5] - B[:, 5]), A[:, 3].mean(), dm.mean(), A[:, 4].mean()))
        if abs(dm).sum(): print('    ms per distinct miss (ratio of means) %.4f; per N: %s' % (d.mean() / dm.mean(), ', '.join('N%d %.4f (%+.2f ms, %+.1f)' % (n, d[k].mean() / dm[k].mean(), d[k].mean(), dm[k].mean()) for n in (2, 3, 4) for k in [B[:, 2] == n] if k.any())))
        c = B[:, 4]
        if not abs(dm).sum():
            print('    ms per copy %.4f; by copies per window: %s' % (d.sum() / c.sum(), ', '.join('%d-%d: n %d %+.2f ms (%.3f per copy)' % (lo, hi - 1, k.sum(), d[k].mean(), d[k].sum() / max(1, c[k].sum())) for lo, hi in ((0, 5), (5, 15), (15, 30), (30, 50), (50, 200)) for k in [(c >= lo) & (c < hi)] if k.any())))
            print('    per N: %s' % ', '.join('N%d %+.2f ms, %.1f copies' % (n, d[k].mean(), c[k].mean()) for n in (2, 3, 4) for k in [B[:, 2] == n] if k.any()))
