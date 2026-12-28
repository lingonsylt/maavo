#!/usr/bin/env python3
"""M10.1 item 4: QSA block-selection churn between consecutive tokens, from a MAAVO_M101_SEL dump (src/models/qwen4/engine/prefill.cpp).
Record: int32 layer, pos0, T, then T x (int32 nsel, nsel x int32 block id). Blocks are 4 positions. The last complete chunk of every layer is used.
Output per layer: new blocks per token (selected now, not selected by the previous token), and the misses per token of an LRU cache of K blocks per layer that holds the blocks
selected by earlier tokens of the chunk (K = 512 is the previous token's set only).  Usage: m10_1_churn.py SEL.bin [OUT.json]
"""
import struct, sys, json
import numpy as np

def load(path):
    d = open(path, 'rb').read(); i = 0; recs = {}
    while i + 12 <= len(d):
        layer, pos0, T = struct.unpack_from('<iii', d, i); i += 12
        toks = []
        for _ in range(T):
            n, = struct.unpack_from('<i', d, i); i += 4
            toks.append(np.frombuffer(d, np.int32, n, i).copy()); i += 4 * n
        recs[layer] = (pos0, T, toks)          # the last record of a layer wins (the bench runs a warm-up chunk first)
    return recs

def lru_misses(toks, K, warm):   # warm: tokens not counted (the cache fills first)
    """misses per token of an LRU block cache of K entries; every token touches all of its selected blocks"""
    from collections import OrderedDict
    c = OrderedDict(); miss = []
    for t, s in enumerate(toks):
        m = 0
        for b in s.tolist():
            if b in c: c.move_to_end(b)
            else: m += 1; c[b] = 1
        while len(c) > K: c.popitem(last=False)
        if t >= warm: miss.append(m)
    return float(np.mean(miss)), float(np.percentile(miss, 95)), int(np.max(miss))

def gunion(toks, G):
    """median over non-overlapping groups of G consecutive tokens of |union of the selected sets| / 512 (the M6.2 selstat metric of design B.3)"""
    r = []
    for t0 in range(0, len(toks) - G + 1, G):
        u = set()
        for t in range(t0, t0 + G): u.update(toks[t].tolist())
        r.append(len(u) / 512.0)
    return float(np.median(r))

WARM = 1024

def main():
    recs = load(sys.argv[1]); out = {}
    caps = [512, 640, 768, 1024, 1536, 2048, 4096]
    print('layer pos0 T nsel | new blocks per token: mean median p95 max | LRU misses/token (mean) at K=' + ' '.join(map(str, caps)))
    allnew = []
    for layer in sorted(recs):
        pos0, T, toks = recs[layer]
        new = [len(set(toks[t].tolist()) - set(toks[t - 1].tolist())) for t in range(1, T)]
        lr = {K: lru_misses(toks, K, WARM) for K in caps}
        allnew.append(new)
        gu = {G: gunion(toks, G) for G in (4, 8, 16, 32)}
        out[layer] = dict(pos0=pos0, T=T, nsel=int(np.mean([len(x) for x in toks])), new_mean=float(np.mean(new)), new_median=float(np.median(new)), new_p95=float(np.percentile(new, 95)), new_max=int(np.max(new)),
                          gunion=gu, lru={K: dict(mean=v[0], p95=v[1], max=v[2]) for K, v in lr.items()})
        print(f'{layer:3d} {pos0:6d} {T:4d} {out[layer]["nsel"]:4d} | {np.mean(new):6.2f} {np.median(new):5.1f} {np.percentile(new, 95):5.1f} {np.max(new):4d} | ' + ' '.join(f'{lr[K][0]:6.2f}' for K in caps))
    a = np.concatenate(allnew)
    out['all'] = dict(new_mean=float(a.mean()), new_median=float(np.median(a)), new_p95=float(np.percentile(a, 95)), new_max=int(a.max()),
                      lru={K: float(np.mean([out[l]['lru'][K]['mean'] for l in out if l != 'all'])) for K in caps})
    gm = {G: float(np.mean([out[l]['gunion'][G] for l in out if l != 'all'])) for G in (4, 8, 16, 32)}
    out['all_gunion'] = gm
    print('median union of G consecutive tokens / 512, mean over layers: ' + ' '.join(f'G={G}: {v:.3f}' for G, v in gm.items()))
    print('all layers: new/token mean %.2f median %.1f p95 %.1f max %d; LRU mean misses/token: %s' % (a.mean(), np.median(a), np.percentile(a, 95), a.max(), out['all']['lru']))
    if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)

if __name__ == '__main__':
    main()
