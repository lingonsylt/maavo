#!/usr/bin/env python3
"""M10.1 item 2: cross-session expert union and cache misses on route dumps of interleaved agent replays.
Input: a MAAVO_M101_ROUTE dump (records: int32 0x57, ntok, pos0, then ntok*40*8 uint8 expert ids), the server log and the replay jsonl of the same run.
Models of docs/design/m10_concurrency.md (2.6, 2.8, appendix B): union per layer for C sessions x window w; LFU-with-decay cache (half-life 125 selections), layers 0,4,..,36.
Usage: m10_1_routes.py ROUTE SERVERLOG JSONL OUT.json [--warm N] [--layers 10|40]
"""
import argparse, json, re, struct, sys, itertools
import numpy as np

NL = 40

def load_route(path):
    d = open(path, 'rb').read(); i = 0; passes = []
    while i + 12 <= len(d):
        magic, ntok, pos0 = struct.unpack_from('<iii', d, i); i += 12
        assert magic == 0x57, (magic, i)
        n = ntok * NL * 8
        if i + n > len(d): break
        passes.append((pos0, ntok, np.frombuffer(d, np.uint8, n, i).reshape(ntok, NL, 8))); i += n
    return passes

def requests(passes):
    """a new request starts where pos0 is not the end of the previous pass"""
    reqs = []; cur = None; end = None
    for pos0, n, a in passes:
        if cur is None or pos0 != end:
            cur = []; reqs.append(cur)
        cur.append((pos0, n, a)); end = pos0 + n
    return reqs

def server_reqs(logpath):
    out = []
    for ln in open(logpath, errors='replace'):
        m = re.match(r'\[req (\d+)\] POST \S+ stream=\d prompt=(\d+) \(reused (\d+)\) gen=(\d+)', ln)
        if m: out.append(tuple(int(x) for x in m.groups()))
    return out

def union_stats(streams, groups, w):
    """mean over layers and passes of the distinct experts per layer when every session of a group contributes w consecutive tokens"""
    res = []
    for g in groups:
        T = min(len(streams[s]) for s in g)
        for j in range(0, T - w + 1, w):
            blk = np.concatenate([streams[s][j:j + w] for s in g], 0)     # [C*w][40][8]
            u = 0
            for l in range(NL): u += len(np.unique(blk[:, l, :]))
            res.append(u / NL)
    return float(np.mean(res)), len(res)

def single_union(streams, n):
    res = []
    for s in streams:
        for j in range(0, len(s) - n + 1, n):
            blk = s[j:j + n]
            res.append(sum(len(np.unique(blk[:, l, :])) for l in range(NL)) / NL)
    return float(np.mean(res))

def simulate(streams, group, S, layers, warm, w=1, half=125.0):
    """C streams interleaved pass by pass (every pass: each stream contributes w consecutive tokens, processed stream by stream).
    One cache of S slots per layer, scores decay by 2^(-1/half) per processed token, the selected experts get +1, a missed expert replaces the lowest-score resident not selected
    by the same token (design B.2). The first `warm` tokens of every stream are processed uncounted; the residents start as the S most used experts of that warm-up."""
    T = min(len(streams[s]) for s in group)
    lam = 2.0 ** (1.0 / half)
    sel_n = miss_n = passes = umiss = 0
    for l in layers:
        cnt = np.zeros(256)
        for s in group: np.add.at(cnt, streams[s][:warm, l, :].ravel(), 1)
        resident = np.zeros(256, bool); resident[np.argsort(-cnt, kind='stable')[:S]] = True
        score = np.zeros(256); g = 0
        for j in range(0, T - w + 1, w):
            counted = j >= warm
            pm = set()
            for s in group:
                for t in range(j, j + w):
                    ss = [int(x) for x in set(streams[s][t, l, :].tolist())]
                    inc = lam ** g; g += 1
                    score[ss] += inc
                    for e in ss:
                        miss = not resident[e]
                        if counted:
                            sel_n += 1
                            if miss: miss_n += 1; pm.add(e)
                        if miss:
                            cand = np.where(resident)[0]
                            cand = cand[~np.isin(cand, ss)]
                            v = cand[np.argmin(score[cand])]
                            resident[v] = False; resident[e] = True
            if counted: umiss += len(pm); passes += 1
    nl = len(layers); C = len(group)
    hit = 1 - miss_n / sel_n
    per_tok = (1 - hit) * 8 * NL                      # misses per token-eval over 40 layers (design 2.8 formula)
    return dict(hit_pct=100 * hit, miss_per_tok=per_tok, miss_per_pass=per_tok * C * w,
                union_miss_per_pass=(umiss / passes) * NL)   # distinct (layer, expert) pairs missing in a pass (a pair selected by several sessions of the pass counts once), 40 layers; `passes` counts passes x sampled layers

def load_corpus(dirn):
    """the M2.3 routing corpus (10 sequences x 4096 tokens x 40 layers x top-8): streams[seq] = [4096][40][8] uint8"""
    meta = json.load(open(dirn + '/routing.json')); raw = np.fromfile(dirn + '/routing.bin', np.uint8)
    nseq = 1 + max(r['sequence'] for r in meta['records']); streams = {}
    for r in meta['records']:
        n = r['n']; ids = np.frombuffer(raw[r['ids_offset']:r['ids_offset'] + n * 8 * 4].tobytes(), np.int32).reshape(n, 8)
        a = streams.setdefault(r['sequence'], np.zeros((4096, NL, 8), np.uint8))
        a[r['pos0']:r['pos0'] + n, r['layer'], :] = ids
    return streams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('route'); ap.add_argument('log'); ap.add_argument('jsonl'); ap.add_argument('out')
    ap.add_argument('--warm', type=int, default=1024); ap.add_argument('--layers', type=int, default=10)
    ap.add_argument('--slots', default='189,180,170,162,153,141,140,132,130'); ap.add_argument('--w', type=int, default=1, help='tokens per session per pass in the cache simulation (k + 1)'); ap.add_argument('--no-union', action='store_true')
    a = ap.parse_args()
    if a.route == 'CORPUS':   # re-run the analysis on the M2.3 corpus (a.log = its directory): the check of this script against the design's tables
        S = load_corpus(a.log); ags = sorted(S)
        res = {'same_seq_union': {n: single_union([S[k] for k in ags], n) for n in range(1, 13)}, 'cross_union': {}}
        # the design's pairings: C=2 pairs (0,5),(1,6)..; C=3 and C=4 as given in appendix B.2 are used for the simulation only; unions use all combinations of a random sample
        import random; rnd = random.Random(7)
        for C in (2, 3, 4):
            groups = [tuple(rnd.sample(ags, C)) for _ in range(60)]
            res['cross_union'][C] = {w: union_stats(S, groups, w) for w in (1, 2, 3, 4)}
        json.dump(res, open(a.out, 'w'), indent=1, default=float)
        print(json.dumps({k: (v if k == 'same_seq_union' else {C: {w: round(x[0], 2) for w, x in d.items()} for C, d in v.items()}) for k, v in res.items()}, default=float))
        return
    passes = load_route(a.route); reqs = requests(passes); sreqs = server_reqs(a.log)
    rows = [json.loads(l) for l in open(a.jsonl)]
    print(f'{len(passes)} passes, {len(reqs)} runs, {len(sreqs)} server generation requests, {len(rows)} jsonl rows')
    # join runs to server requests by order; check first pos0 against the prompt length
    agent_of = {}
    by_prompt = {(r['usage']['prompt_tokens'], r['usage']['completion_tokens']): r.get('agent', 0) for r in rows if r.get('usage')}
    for (rid, prompt, reused, gen) in sreqs:
        if (prompt, gen) in by_prompt: agent_of[rid] = by_prompt[(prompt, gen)]
    streams = {}
    bad = 0
    for k, run in enumerate(reqs):
        if k >= len(sreqs): break
        rid, prompt, reused, gen = sreqs[k]
        ag = agent_of.get(rid)
        if ag is None: ag = -1
        if run[0][0] not in (prompt, prompt - 1): bad += 1
        streams.setdefault(ag, []).append(np.concatenate([x[2] for x in run], 0))
    print('runs whose first pos0 != prompt length:', bad)
    S = {ag: np.concatenate(v, 0) for ag, v in streams.items()}
    ags = sorted(k for k in S if k >= 0)
    print('agents', ags, 'decode tokens', {k: len(S[k]) for k in ags})
    res = {'tokens': {str(k): len(S[k]) for k in ags}}
    st = [S[k] for k in ags]
    # single-sequence union n = 1..8
    res['same_seq_union'] = {n: single_union(st, n) for n in range(1, 13)}
    res['cross_union'] = {}
    for C in (2, 3, 4):
        groups = [g for g in itertools.combinations(ags, C)]
        res['cross_union'][C] = {w: union_stats(S, groups, w) for w in (1, 2, 3, 4)}
    print(json.dumps(res, indent=1, default=float))
    layers = list(range(0, 40, 4)) if a.layers == 10 else list(range(40))
    sim = {}
    for slots in [int(x) for x in a.slots.split(',')]:
        for C in (1, 2, 3, 4):
            groups = list(itertools.combinations(ags, C))
            if C == 1: groups = [(g,) for g in ags]
            r = [simulate(S, g, slots, layers, a.warm, a.w) for g in groups]
            sim[f'{slots}/{C}'] = {k: float(np.mean([x[k] for x in r])) for k in r[0]}
            print(slots, C, {k: round(v, 3) for k, v in sim[f'{slots}/{C}'].items()}, flush=True)
    res['sim'] = sim
    json.dump(res, open(a.out, 'w'), indent=1, default=float)

if __name__ == '__main__':
    main()
