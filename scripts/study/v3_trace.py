"""Task V3: reader of a MAAVO_V3_TRACE file. records(path) yields (type, t_ms, int32 array)."""
import numpy as np, struct, sys, collections
def records(path):
    d = open(path, 'rb').read(); i = 0
    while i + 13 <= len(d):
        ty = chr(d[i]); t, n = struct.unpack_from('<di', d, i + 1); i += 13
        if i + 4 * n > len(d): break
        yield ty, t, np.frombuffer(d, np.int32, n, i); i += 4 * n
def ids_of(w):   # packed pairs of words -> [n][8] uint8
    return np.frombuffer(np.ascontiguousarray(w).tobytes(), np.uint8).reshape(-1, 8)
def bits(w):     # residency snapshot -> [layers][256] bool
    return np.unpackbits(np.frombuffer(w.tobytes(), np.uint8), bitorder='little').reshape(-1, 256).astype(bool)
if __name__ == '__main__':
    for p in sys.argv[1:]:
        c = collections.Counter(); snap = None; req = -1; R = []; last = None; fills = {}
        for ty, t, w in records(p):
            c[ty] += 1
            if ty == 'X': R.append(collections.Counter()); req += 1
            elif ty == 'B': snap = bits(w); tb = t
            elif ty == 'W': last = ('W', int(w[1]))
            elif ty == 'D': last = ('D', int(w[2]))
            elif ty == 'G': last = None
            elif ty == 'E' and R:
                r = R[-1]
                if last and last[0] == 'W':
                    e = w.reshape(-1, 3); L = e[:, 0]; x = ids_of(e[:, 1:]); hit = snap[L[:, None], x]
                    r['pass'] += 1; r['sel'] += hit.size; r['miss'] += (~hit).sum(); r['tok'] += last[1]
                    r['dist'] += len(set((L[:, None] * 256 + x)[~hit].tolist())); r['ms'] += t - tb
                    if r['pass'] <= 5: r['early'] += (~hit).sum()
                elif last: r['dpass'] += 1; r['dms'] += t - tb
                last = None
            elif ty == 'S' and R: R[-1]['start'] += 1; fills[(w[0], w[1])] = t
            elif ty == 'P' and R:
                r = R[-1]; r['prom'] += 1
                if (w[0], w[1]) in fills: r['lat'] += t - fills.pop((w[0], w[1]))
        print(p, dict(c))
        for i, r in enumerate(R):
            P = max(1, r['pass'])
            print(f"req {i} passes {r['pass']} N {r['tok']/P:.2f} miss_sel/pass {r['miss']/P:.1f} distinct/pass {r['dist']/P:.1f} hit {1-r['miss']/max(1,r['sel']):.4f} refills/pass {r['start']/P:.1f} first5 {r['early']/5:.0f} lat ms {r['lat']/max(1,r['prom']):.2f} verify ms {r['ms']/P:.2f} draft {r['dms']/max(1,r['dpass']):.2f}")
