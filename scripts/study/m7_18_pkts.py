#!/usr/bin/env python3
# Decode a M718_SHIM_OUT packet log (see m7_18_shim.cpp). Usage: m7_18_pkts.py <log> [max_rows]
import struct, sys, collections
f = open(sys.argv[1], 'rb').read(); mx = int(sys.argv[2]) if len(sys.argv) > 2 else 20
ty = {0: 'VENDOR', 1: 'INVALID', 2: 'KERNEL', 3: 'BARRIER_AND', 4: 'AGENT', 5: 'BARRIER_OR'}
sc = {0: 'none', 1: 'agent', 2: 'system'}
rows = []; n = 0
for o in range(0, len(f), 76):
    qid, ix = struct.unpack_from('<iQ', f, o); pk = f[o + 12:o + 76]
    h, setup = struct.unpack_from('<HH', pk, 0)
    t = h & 0xff; bar = (h >> 8) & 1; acq = (h >> 9) & 3; rel = (h >> 11) & 3
    d = dict(q=qid, ix=ix, type=ty.get(t, t), bar=bar, acq=sc[acq], rel=sc[rel])
    if t == 2:
        wx, wy, wz = struct.unpack_from('<HHH', pk, 4); gx, gy, gz, priv, grp = struct.unpack_from('<IIIII', pk, 12)
        ko, ka, _, cs = struct.unpack_from('<QQQQ', pk, 32)
        d.update(grid=gx // max(wx, 1), wg=wx, priv=priv, lds=grp, kobj=hex(ko), kernarg=hex(ka), sig=int(cs != 0))
    rows.append(d)
c = collections.Counter((r['q'], r['type'], r['bar'], r['acq'], r['rel'], r.get('sig')) for r in rows)
print('packets', len(rows)); print('queue type bar acq rel completion_signal : count')
for k, v in sorted(c.items(), key=lambda kv: -kv[1]): print(k, v)
print('--- last %d packets' % mx)
for r in rows[-mx:]: print(r)
