#!/usr/bin/env python3
"""M12.2: converts the recorded routing of M2.3 (corpus) or M10.1 (real agent traffic) to [token][40][8] uint8 plus a parts file for m12_2_cache_sim.
usage: m12_2_routes.py corpus <m2.3/ref-f32/routing> OUT | m12_2_routes.py agent <m10.1/routes4/r4.route> OUT"""
import sys, json, struct
import numpy as np
kind, src, out = sys.argv[1:4]
if kind == 'corpus':
    m = json.load(open(src + '.json')); raw = np.memmap(src + '.bin', np.uint8, 'r'); a = np.zeros((40960, 40, 8), np.uint8)
    for r in m['records']:
        g = r['sequence'] * 4096 + r['pos0']; n = r['n']
        a[g:g + n, r['layer']] = np.frombuffer(raw[r['ids_offset']:r['ids_offset'] + n * 32], '<i4').reshape(n, 8)
    parts = [(0, 11673), (11673, 18340), (18340, 23147), (23147, 29718), (29718, 36439), (36439, 40960)]   # M2.3 report, section 2
else:
    d = open(src, 'rb').read(); i = 0; seqs = []; end = None
    while i + 12 <= len(d):
        mg, n, p0 = struct.unpack_from('<iii', d, i); i += 12; assert mg == 0x57
        if i + n * 320 > len(d): break
        x = np.frombuffer(d, np.uint8, n * 320, i).reshape(n, 40, 8); i += n * 320
        if p0 != end: seqs.append([])
        seqs[-1].append(x); end = p0 + n
    seqs = [np.concatenate(s) for s in seqs]; print('requests', len(seqs), 'tokens', [len(s) for s in seqs][:20])
    a = np.concatenate(seqs); q = len(a) // 6; parts = [(k * q, (k + 1) * q) for k in range(6)]
a.tofile(out + '.u8'); open(out + '.parts', 'w').write(''.join(f'{x} {y}\n' for x, y in parts)); print(a.shape)
