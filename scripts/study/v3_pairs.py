"""Task V3: process pairs. v3_pairs.py DIR TAG:session,session ... -- ARM ...   One value per (tag, session): mean per round of verify + draft, arm minus N; t interval over the pairs."""
import sys, numpy as np
sys.path.insert(0, 'scripts/study')
from v3_cost import load
T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
k = sys.argv.index('--'); d = sys.argv[1]
pairs = [(t.split(':')[0], s) for t in sys.argv[2:k] for s in t.split(':')[1].split(',')]
for a in sys.argv[k+1:]:
    v = []; txt = []
    for t, s in pairs:
        try: A, _ = load(f'{d}/{t}_{s}_{a}.txt'); B, _ = load(f'{d}/{t}_{s}_N.txt')
        except FileNotFoundError: continue
        assert len(A) == len(B)
        x = (A[:, 1] - B[:, 1]).mean(); y = (A[:, 5] - B[:, 5]).mean(); v.append((x + y, x, y, A[:, 3].mean() - B[:, 3].mean(), A[:, 4].mean() - B[:, 4].mean(), B[:, 1].mean() + B[:, 5].mean()))
        txt.append(f'{t}/{s} {x+y:+.3f}')
    v = np.array(v); n = len(v); h = T[n-1] * v.std(0, ddof=1) / n**.5; m = v.mean(0)
    print(f'{a}: round {m[0]:+.3f} [{m[0]-h[0]:+.3f}, {m[0]+h[0]:+.3f}] ms of {m[5]:.2f} (verify {m[1]:+.3f}, draft {m[2]:+.3f}), distinct misses {m[3]:+.2f}, refills {m[4]:+.2f}, {n} pairs: ' + ', '.join(txt))
