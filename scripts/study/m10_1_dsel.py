#!/usr/bin/env python3
"""M10.1 item 4, decode side: churn of the selected blocks of the LAST QSA layer over real decode tokens (MAAVO_M101_DSEL dump of a plain-decode replay).
Record: int32 0x44, ntok, pos0, then per token int32 nsel and nsel x int32 block id. Requests are the runs of consecutive positions; a request belongs to the agent
whose (prompt, completion) tokens match the server log. Per agent, the requests' tokens are concatenated (the block cache of a session survives between its requests).
Usage: m10_1_dsel.py DSEL SERVERLOG JSONL"""
import struct, sys, re, json
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from m10_1_churn import lru_misses, gunion   # noqa (m10_1_churn runs main() on import; guarded below)

d = open(sys.argv[1], 'rb').read(); i = 0; passes = []
while i + 12 <= len(d):
    mg, n, pos0 = struct.unpack_from('<iii', d, i); i += 12
    assert mg == 0x44
    for t in range(n):
        k, = struct.unpack_from('<i', d, i); i += 4
        passes.append((pos0 + t, np.frombuffer(d, np.int32, max(k, 0), i).copy())); i += 4 * max(k, 0)
runs = []; end = None
for pos, s in passes:
    if end is None or pos != end: runs.append([])
    runs[-1].append((pos, s)); end = pos + 1
sreq = [tuple(int(x) for x in m.groups()) for m in (re.match(r'\[req (\d+)\] POST \S+ stream=\d prompt=(\d+) \(reused (\d+)\) gen=(\d+)', l) for l in open(sys.argv[2], errors='replace')) if m]
rows = [json.loads(l) for l in open(sys.argv[3])]
by = {(r['usage']['prompt_tokens'], r['usage']['completion_tokens']): r['agent'] for r in rows}
print(len(passes), 'decode tokens,', len(runs), 'runs,', len(sreq), 'server requests')
ag = {}
for run, (rid, prompt, reused, gen) in zip(runs, sreq):
    ag.setdefault(by.get((prompt, gen), -1), []).append(run)
caps = [512, 1024, 2048, 4096]
for lo, hi in ((0, 10**9), (0, 45000), (45000, 10**9)):
    news = []; toks_by_agent = []
    for a, rs in ag.items():
        toks = [s for r in rs for (pos, s) in r if lo <= pos < hi]
        if len(toks) < 200: continue
        # new blocks vs previous token inside a request only
        for r in rs:
            tt = [s for (pos, s) in r if lo <= pos < hi]
            news += [len(set(tt[t].tolist()) - set(tt[t - 1].tolist())) for t in range(1, len(tt))]
        toks_by_agent.append(toks)
    if not news: continue
    lr = {K: float(np.mean([lru_misses(t, K, min(500, len(t) // 3))[0] for t in toks_by_agent])) for K in caps}
    gu = {G: float(np.mean([gunion(t, G) for t in toks_by_agent])) for G in (4, 8, 16, 32)}
    print(f'positions {lo}..{hi}: {sum(len(t) for t in toks_by_agent)} tokens, new blocks/token mean {np.mean(news):.1f} median {np.median(news):.0f} p95 {np.percentile(news, 95):.0f}; '
          f'LRU misses/token ' + ' '.join(f'K={K}: {v:.1f}' for K, v in lr.items()) + '; union/512 ' + ' '.join(f'G={G}: {v:.2f}' for G, v in gu.items()))
