#!/usr/bin/env python3
"""Task M2.3 analysis: expert-routing skew, cache simulation, router prediction, miss cost.

Run with:  python3 -I scripts/tools/m23_analyze.py STAGE [--dir bench/results/m2.3] [--jobs 10]
Stages (each reads the previous stages' JSON/NPZ from --dir):
  skew     routing skew, entropy, rank stability across corpus parts, static-policy closed forms,
           and the expert profile file (expert_profile_iq4xs.bin/.json)
  sim      per-layer cache simulation of all policies and slot counts (decode-order token stream)
  pred     router-prediction accuracy and the fraction of the best policy's misses it would catch
  cost     expected miss cost per token (small discrete-event model of the PCIe link and the CPU lane)
  all      all of the above in order

Inputs (written by maavo-ref, see docs/reports/task_m2.3_report.md):
  <dir>/ref-f32/routing.{bin,json}   --routing (--routing-no-logits)
  <dir>/ref-f32/predict.{bin,json}   --predict
Only the standard library and numpy are used.
"""
import argparse, hashlib, json, os, struct, sys, time
from collections import OrderedDict
from multiprocessing import get_context
Pool = get_context("fork").Pool
import numpy as np

NL, NE, K = 40, 256, 8
N_CTX = 4096
PARTS = ["prose_en", "code_cpp", "code_py", "text_de", "text_zh", "text_sv"]
# token counts per part: `maavo-tokenize --no-escape --ids --no-bos -f <part>`; the concatenation equals the
# whole-file tokenization of parity_all.txt, whose first 40960 tokens are bit-identical to the tokens stored in
# bench/results/m0.1/ud-iq4_xs/ref/logits_c4096.kld (checked while writing this script).
PART_TOKENS = [11673, 6667, 4807, 6571, 6721, 5793]
GROUPS = {"prose": [0], "code": [1, 2], "de": [3], "zh": [4], "sv": [5]}
SLOTS = [128, 150, 170, 180, 190, 200, 220]
COVER_S = [64, 128, 170, 200]
LRU_EXTRA = 32
LFU_HALF_LIVES = [32, 64, 125, 250, 1000, 4000, 16000]
S_DETAIL = 180
# lane costs, microseconds per expert (docs/archive/MASTER_PLAN.md 6.2 and D5; M0.2 spike)
COST_ZEROCOPY = 63.0
COST_COPY = 72.5
COST_CPU_READ = 29.0
CPU_HANDSHAKE = 1.72
TOK_PER_S_ROOFLINE = 226.0

# ---------------------------------------------------------------- data


def part_bounds(n):
    if n != N_CTX * 10:
        return [(0, n)], ["all"]
    off = np.concatenate([[0], np.cumsum(PART_TOKENS)])
    b = [(int(off[i]), int(min(off[i + 1], n))) for i in range(len(PARTS))]
    return b, PARTS


def load_routing(d):
    pre = os.path.join(d, "ref-f32", "routing")
    j = json.load(open(pre + ".json"))
    raw = np.memmap(pre + ".bin", dtype=np.uint8, mode="r")
    recs = j["records"]
    n_tok = max(r["sequence"] * N_CTX + r["pos0"] + r["n"] for r in recs)
    ids = np.zeros((NL, n_tok, K), np.uint8)
    wts = np.zeros((NL, n_tok, K), np.float32)
    seen = np.zeros((NL, n_tok), bool)
    for r in recs:
        if r["layer"] >= NL:
            continue
        g0 = r["sequence"] * N_CTX + r["pos0"]
        n = r["n"]
        ids[r["layer"], g0:g0 + n] = np.frombuffer(raw[r["ids_offset"]:r["ids_offset"] + n * K * 4], dtype="<i4").reshape(n, K)
        wts[r["layer"], g0:g0 + n] = np.frombuffer(raw[r["weights_offset"]:r["weights_offset"] + n * K * 4], dtype="<f4").reshape(n, K)
        seen[r["layer"], g0:g0 + n] = True
    if not seen.all():
        raise SystemExit("routing capture has holes: %d (layer, token) cells missing" % int((~seen).sum()))
    return ids, wts


def load_predict(d, n_tok):
    pre = os.path.join(d, "ref-f32", "predict")
    j = json.load(open(pre + ".json"))
    raw = np.memmap(pre + ".bin", dtype=np.uint8, mode="r")
    pred = np.zeros((2, NL, n_tok, 16), np.uint8)  # [variant][target layer][token][rank]
    seen = np.zeros((2, NL, n_tok), bool)
    for r in j["records"]:
        g0 = r["sequence"] * N_CTX + r["pos0"]
        n = r["n"]
        pred[r["variant"], r["target"], g0:g0 + n] = np.frombuffer(raw[r["offset"]:r["offset"] + n * 16], dtype=np.uint8).reshape(n, 16)
        seen[r["variant"], r["target"], g0:g0 + n] = True
    if not seen[:, 1:].all():
        raise SystemExit("prediction capture has holes")
    return pred


def counts_of(ids):
    """counts[part?] helper: ids [NL][n][8] -> [NL][256]"""
    out = np.zeros((ids.shape[0], NE), np.int64)
    for L in range(ids.shape[0]):
        out[L] = np.bincount(ids[L].ravel(), minlength=NE)
    return out


def top_set(counts_row, s):
    """top-s experts by count, ties to the lower id"""
    order = np.argsort(-counts_row, kind="stable")
    return order[:s]


def rankdata(x):
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt)
    avg = csum - (cnt - 1) / 2.0
    return avg[inv]


def spearman_matrix(cnt):  # cnt [g][NE] -> [g][g]
    r = np.array([rankdata(c) for c in cnt])
    r = r - r.mean(1, keepdims=True)
    nrm = np.sqrt((r * r).sum(1))
    return (r @ r.T) / np.outer(nrm, nrm)

# ---------------------------------------------------------------- stage skew


def write_profile(d, counts, n_tokens):
    rank = np.zeros((NL, NE), np.uint16)
    for L in range(NL):
        rank[L] = np.argsort(-counts[L], kind="stable").astype(np.uint16)
    path = os.path.join(d, "expert_profile_iq4xs.bin")
    with open(path, "wb") as f:
        f.write(b"MAVOEPRF")
        f.write(struct.pack("<IIIIQ", 1, NL, NE, K, n_tokens))
        f.write(counts.astype("<u4").tobytes())
        f.write(rank.astype("<u2").tobytes())
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    cov = {}
    for s in [64, 128, 170, 180, 200]:
        cov[str(s)] = [float(np.sort(counts[L])[::-1][:s].sum() / counts[L].sum()) for L in range(NL)]
    desc = {
        "file": "expert_profile_iq4xs.bin",
        "sha256": sha,
        "bytes": os.path.getsize(path),
        "model": "Qwen4-35B-A3B UD-IQ4_XS (trunk layers 0..39; expert ids are the GGUF expert-axis indices 0..255)",
        "source": "maavo-ref F32 reference routing over bench/corpus/parity_all.txt, 10 chunks of 4096 tokens, each chunk a fresh "
                  "context, all 40960 positions counted (prefill of the corpus, teacher forced). Counts are top-8 selections per expert.",
        "layout": {
            "header": "8 bytes magic 'MAVOEPRF', then little endian uint32 version=1, n_layer=40, n_expert=256, top_k=8, then uint64 n_tokens",
            "header_bytes": 8 + 4 * 4 + 8,
            "counts": "uint32 [40][256]: selections of expert e in layer L over all n_tokens (each token selects 8, so each layer sums to 8*n_tokens)",
            "rank": "uint16 [40][256]: expert ids of layer L from the most to the least selected; ties go to the lower id",
        },
        "n_tokens": int(n_tokens),
        "selections_per_layer": int(n_tokens * K),
        "caveat": "6 text domains, 40960 tokens. The held-out analysis in docs/reports/task_m2.3_report.md shows how well a profile from "
                  "other domains transfers; this file is built from all six domains together.",
        "coverage_of_top_s_by_layer": cov,
        "counts": counts.tolist(),
        "rank": rank.tolist(),
    }
    json.dump(desc, open(os.path.join(d, "expert_profile_iq4xs.json"), "w"), indent=1)
    return rank


def stage_skew(d):
    ids, wts = load_routing(d)
    n = ids.shape[1]
    bounds, names = part_bounds(n)
    total = counts_of(ids)
    part_counts = np.zeros((len(bounds), NL, NE), np.int64)
    for p, (a, b) in enumerate(bounds):
        part_counts[p] = counts_of(ids[:, a:b])
    assert (part_counts.sum(0) == total).all()
    sel_per_layer = total.sum(1)
    out = {"n_tokens": int(n), "parts": names, "part_tokens": [b - a for a, b in bounds]}
    # coverage and entropy
    cover = {}
    for s in COVER_S + SLOTS:
        cover[str(s)] = [float(np.sort(total[L])[::-1][:s].sum() / sel_per_layer[L]) for L in range(NL)]
    p = total / sel_per_layer[:, None]
    ent = [float(-(p[L][p[L] > 0] * np.log2(p[L][p[L] > 0])).sum()) for L in range(NL)]
    out["coverage_top_s_by_layer"] = cover
    out["entropy_bits_by_layer"] = ent
    out["entropy_max_bits"] = 8.0
    out["effective_experts_by_layer"] = [float(2 ** e) for e in ent]
    out["experts_never_selected_by_layer"] = [int((total[L] == 0).sum()) for L in range(NL)]
    # weight-mass coverage at S=180 (router weight, not selection count)
    wm = []
    for L in range(NL):
        w = np.bincount(ids[L].ravel(), weights=wts[L].ravel(), minlength=NE)
        top = top_set(total[L], S_DETAIL)
        wm.append(float(w[top].sum() / w.sum()))
    out["weight_mass_coverage_s180_by_layer"] = wm
    # rank stability across parts
    sm = np.zeros((len(bounds), len(bounds), NL))
    for L in range(NL):
        sm[:, :, L] = spearman_matrix(part_counts[:, L, :])
    out["spearman_part_pairs_mean_over_layers"] = np.round(sm.mean(2), 4).tolist()
    out["spearman_part_pairs_min_over_layers"] = np.round(sm.min(2), 4).tolist()
    iu = np.triu_indices(len(bounds), 1)
    out["spearman_offdiag_mean_by_layer"] = [float(sm[:, :, L][iu].mean()) for L in range(NL)]
    gi = list(GROUPS)
    gc = np.zeros((len(gi), NL, NE), np.int64)
    for g, k in enumerate(gi):
        for pidx in GROUPS[k]:
            if pidx < len(bounds):
                gc[g] += part_counts[pidx]
    if len(bounds) == len(PARTS):
        gm = np.zeros((len(gi), len(gi), NL))
        for L in range(NL):
            gm[:, :, L] = spearman_matrix(gc[:, L, :])
        out["groups"] = gi
        out["spearman_group_pairs_mean_over_layers"] = np.round(gm.mean(2), 4).tolist()
        out["spearman_group_pairs_min_over_layers"] = np.round(gm.min(2), 4).tolist()
        # overlap of the top-S sets between groups
        for s in (170, 180):
            ov = np.zeros((len(gi), len(gi)))
            for L in range(NL):
                sets = [set(top_set(gc[g, L], s).tolist()) for g in range(len(gi))]
                for a in range(len(gi)):
                    for b in range(len(gi)):
                        ov[a, b] += len(sets[a] & sets[b]) / s
            out["top%d_set_overlap_groups_mean" % s] = np.round(ov / NL, 4).tolist()
    # static policies, closed form (oracle: same data; held-out: profile from the other parts)
    static = {}
    for s in SLOTS:
        orc = [float(total[L][top_set(total[L], s)].sum() / sel_per_layer[L]) for L in range(NL)]
        hit = np.zeros(NL)
        per_part = np.zeros((len(bounds), NL))
        for pidx in range(len(bounds)):
            for L in range(NL):
                other = total[L] - part_counts[pidx, L]
                h = part_counts[pidx, L][top_set(other, s)].sum()
                hit[L] += h
                per_part[pidx, L] = h / part_counts[pidx, L].sum()
        static[str(s)] = {"oracle_hit_by_layer": orc, "heldout_hit_by_layer": (hit / sel_per_layer).tolist(),
                          "heldout_hit_by_part_mean_over_layers": per_part.mean(1).tolist()}
    out["static"] = static
    json.dump(out, open(os.path.join(d, "skew.json"), "w"), indent=1)
    write_profile(d, total, n)
    np.save(os.path.join(d, "part_counts.npy"), part_counts)
    print("skew: done; mean over layers of the share covered by the top 64/128/170/200 experts:",
          [round(float(np.mean(cover[str(s)])), 4) for s in COVER_S],
          "mean entropy %.3f bits" % float(np.mean(ent)))

# ---------------------------------------------------------------- stage sim

G = {}  # shared with the worker processes (fork)


def _lru(seq, S, probe=None, t0=0, t1=None):
    od = OrderedDict()
    n = len(seq)
    t1 = n if t1 is None else t1
    mask = bytearray(n * K)
    jobs = None if probe is None else [[0] * n, [0] * n]
    for t in range(t0, t1):
        row = seq[t]
        if probe is not None:
            for v in (0, 1):
                m = 0
                pr = probe[v][t]
                for r in range(16):
                    if pr[r] not in od:
                        m |= 1 << r
                jobs[v][t] = m
        miss = []
        for k, e in enumerate(row):
            if e in od:
                od.move_to_end(e)
            else:
                miss.append(k)
        for k in miss:
            mask[t * K + k] = 1
            od[row[k]] = None
        while len(od) > S:
            od.popitem(last=False)
    return mask, jobs


def _lfu(seq, S, hl, admit, probe=None):
    n = len(seq)
    base = 2.0 ** (1.0 / hl)
    inc = 1.0
    s = [0.0] * NE
    res = set()
    mask = bytearray(n * K)
    jobs = None if probe is None else [[0] * n, [0] * n]
    for t in range(n):
        row = seq[t]
        inc *= base
        if inc > 1e150:
            s = [x / 1e150 for x in s]
            inc /= 1e150
        if probe is not None:
            for v in (0, 1):
                m = 0
                pr = probe[v][t]
                for r in range(16):
                    if pr[r] not in res:
                        m |= 1 << r
                jobs[v][t] = m
        miss = []
        for k, e in enumerate(row):
            s[e] += inc
            if e not in res:
                miss.append(k)
        for k in miss:
            e = row[k]
            mask[t * K + k] = 1
            if len(res) < S:
                res.add(e)
            else:
                m = min(res, key=s.__getitem__)
                if (not admit) or s[e] > s[m]:
                    res.discard(m)
                    res.add(e)
    return mask, jobs


def _hybrid(seq, static_mask, nlru, t0, t1, mask, probe=None, jobs=None):
    """static set (bool list) + an LRU of nlru slots for everything else, over tokens t0..t1 (LRU starts cold)"""
    od = OrderedDict()
    for t in range(t0, t1):
        row = seq[t]
        if probe is not None:
            for v in (0, 1):
                m = 0
                pr = probe[v][t]
                for r in range(16):
                    e = pr[r]
                    if not (static_mask[e] or e in od):
                        m |= 1 << r
                jobs[v][t] = m
        miss = []
        for k, e in enumerate(row):
            if static_mask[e]:
                continue
            if e in od:
                od.move_to_end(e)
            else:
                miss.append(k)
        for k in miss:
            mask[t * K + k] = 1
            od[row[k]] = None
        while len(od) > nlru:
            od.popitem(last=False)


def _static_mask_from(counts_row, s):
    m = [False] * NE
    for e in top_set(counts_row, s).tolist():
        m[e] = True
    return m


def policies():
    p = ["static_oracle", "static_heldout", "lru"]
    p += ["lfu_hl%d" % h for h in LFU_HALF_LIVES]
    p += ["lfu_noadmit_hl%d" % h for h in LFU_HALF_LIVES[2:5]]
    p += ["hybrid_oracle", "hybrid_heldout"]
    return p


def run_policy(pol, L, S, probe=None):
    """returns (miss mask bytearray [n*8], jobs or None) for layer L, S slots"""
    seq = G["seq"][L]
    n = len(seq)
    bounds = G["bounds"]
    total = G["total"][L]
    if pol == "static_oracle":
        sm = _static_mask_from(total, S)
        mask = bytearray(n * K)
        jobs = None if probe is None else [[0] * n, [0] * n]
        for t in range(n):
            for k, e in enumerate(seq[t]):
                if not sm[e]:
                    mask[t * K + k] = 1
            if probe is not None:
                for v in (0, 1):
                    m = 0
                    for r in range(16):
                        if not sm[probe[v][t][r]]:
                            m |= 1 << r
                    jobs[v][t] = m
        return mask, jobs
    if pol == "static_heldout":
        mask = bytearray(n * K)
        jobs = None if probe is None else [[0] * n, [0] * n]
        for p, (a, b) in enumerate(bounds):
            sm = _static_mask_from(total - G["part_counts"][p][L], S)
            for t in range(a, b):
                for k, e in enumerate(seq[t]):
                    if not sm[e]:
                        mask[t * K + k] = 1
                if probe is not None:
                    for v in (0, 1):
                        m = 0
                        for r in range(16):
                            if not sm[probe[v][t][r]]:
                                m |= 1 << r
                        jobs[v][t] = m
        return mask, jobs
    if pol == "lru":
        return _lru(seq, S, probe)
    if pol.startswith("lfu_noadmit_hl"):
        return _lfu(seq, S, int(pol.split("hl")[1]), False, probe)
    if pol.startswith("lfu_hl"):
        return _lfu(seq, S, int(pol.split("hl")[1]), True, probe)
    if pol == "hybrid_oracle":
        mask = bytearray(n * K)
        jobs = None if probe is None else [[0] * n, [0] * n]
        _hybrid(seq, _static_mask_from(total, S - LRU_EXTRA), LRU_EXTRA, 0, n, mask, probe, jobs)
        return mask, jobs
    if pol == "hybrid_heldout":
        mask = bytearray(n * K)
        jobs = None if probe is None else [[0] * n, [0] * n]
        for p, (a, b) in enumerate(bounds):
            _hybrid(seq, _static_mask_from(total - G["part_counts"][p][L], S - LRU_EXTRA), LRU_EXTRA, a, b, mask, probe, jobs)
        return mask, jobs
    raise ValueError(pol)


def _sim_worker(args):
    L, pols = args
    bounds = G["bounds"]
    res = {}
    masks = {}
    for pol in pols:
        for S in SLOTS:
            mask, _ = run_policy(pol, L, S)
            arr = np.frombuffer(bytes(mask), np.uint8).reshape(-1, K)
            res[(pol, S)] = [int(arr[a:b].sum()) for a, b in bounds]
            if S == S_DETAIL:
                masks[pol] = np.packbits(arr.astype(bool), axis=1, bitorder="little").ravel()
    return L, res, masks


def init_globals(d, with_probe=False):
    ids, _ = load_routing(d)
    n = ids.shape[1]
    G["bounds"], G["names"] = part_bounds(n)
    G["seq"] = [ids[L].tolist() for L in range(NL)]
    G["ids"] = ids
    G["total"] = counts_of(ids)
    G["part_counts"] = np.load(os.path.join(d, "part_counts.npy"))
    G["n"] = n


def stage_sim(d, jobs):
    init_globals(d)
    n = G["n"]
    pols = policies()
    t0 = time.time()
    with Pool(jobs) as pool:
        results = pool.map(_sim_worker, [(L, pols) for L in range(NL)], chunksize=1)
    results.sort(key=lambda x: x[0])
    misses = {}
    for pol in pols:
        for S in SLOTS:
            arr = np.array([r[1][(pol, S)] for r in results])  # [NL][parts]
            misses["%s@%d" % (pol, S)] = arr.tolist()
    out = {"n_tokens": n, "parts": G["names"], "part_tokens": [b - a for a, b in G["bounds"]], "slots": SLOTS,
           "policies": pols, "misses_by_layer_part": misses, "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(d, "sim_misses.json"), "w"))
    npz = {}
    for pol in pols:
        npz[pol] = np.stack([r[2][pol] for r in results])  # [NL][n*8/8 bytes]
    np.savez_compressed(os.path.join(d, "miss_masks_s%d.npz" % S_DETAIL), **npz)
    print("sim: done in %.0f s" % (time.time() - t0))


def summarize_sim(d):
    j = json.load(open(os.path.join(d, "sim_misses.json")))
    n = j["n_tokens"]
    sel = n * K
    rows = {}
    for key, arr in j["misses_by_layer_part"].items():
        a = np.array(arr)
        rows[key] = {"hit": float(1 - a.sum() / (sel * NL)), "misses_per_token": float(a.sum() / n),
                     "hit_by_layer": (1 - a.sum(1) / sel).tolist(),
                     "hit_by_part": (1 - a.sum(0) / (np.array(j["part_tokens"]) * K * NL)).tolist()}
    return j, rows

# ---------------------------------------------------------------- stage pred


def best_honest(rows, S=S_DETAIL):
    cand = [p for p in policies() if p not in ("static_oracle", "hybrid_oracle")]
    cand.sort(key=lambda p: -rows["%s@%d" % (p, S)]["hit"])
    return cand


def _probe_worker(args):
    L, pol, S = args
    probe = G["probe"][:, L]  # [2][n][16] -> python lists
    pr = [probe[0].tolist(), probe[1].tolist()]
    mask, jobs = run_policy(pol, L, S, pr)
    return L, np.frombuffer(bytes(mask), np.uint8).reshape(-1, K), np.array(jobs, np.uint16)


def stage_pred(d, jobs):
    init_globals(d)
    n = G["n"]
    ids = G["ids"]
    pred = load_predict(d, n)
    G["probe"] = pred
    # --- accuracy: fraction of the true layer-j experts contained in the predicted top-k
    cov = {}
    base_static = {}
    base_prev = []
    for v in (0, 1):
        for k in (8, 12, 16):
            cov["v%d_k%d" % (v, k)] = [None] * NL
    for L in range(1, NL):
        truth = ids[L].astype(np.int64)
        for v in (0, 1):
            P = pred[v, L].astype(np.int64)
            for k in (8, 12, 16):
                oh = np.zeros((n, NE), bool)
                np.put_along_axis(oh, P[:, :k], True, axis=1)
                hit = np.take_along_axis(oh, truth, axis=1)
                cov["v%d_k%d" % (v, k)][L] = float(hit.mean())
        # baselines: static top-k by frequency; the previous token's own selection in the same layer
    for k in (8, 12, 16):
        base_static[str(k)] = [None] + [float(G["total"][L][top_set(G["total"][L], k)].sum() / (n * K)) for L in range(1, NL)]
    prev = [None]
    for L in range(1, NL):
        t = ids[L].astype(np.int64)
        oh = np.zeros((n - 1, NE), bool)
        np.put_along_axis(oh, t[:-1], True, axis=1)
        prev.append(float(np.take_along_axis(oh, t[1:], axis=1).mean()))
    # per-part accuracy at k=8,16 (layers 1..39 mean)
    per_part = {}
    for v in (0, 1):
        for k in (8, 16):
            vals = []
            for a, b in G["bounds"]:
                s = 0.0
                for L in range(1, NL):
                    P = pred[v, L, a:b].astype(np.int64)
                    oh = np.zeros((b - a, NE), bool)
                    np.put_along_axis(oh, P[:, :k], True, axis=1)
                    s += np.take_along_axis(oh, ids[L, a:b].astype(np.int64), axis=1).mean()
                vals.append(s / (NL - 1))
            per_part["v%d_k%d" % (v, k)] = vals
    out = {"n_tokens": n, "coverage_by_layer": cov, "coverage_mean_layers_1_39": {k: float(np.mean(v[1:])) for k, v in cov.items()},
           "baseline_static_topk_by_layer": base_static, "baseline_prev_token_same_layer_by_layer": prev,
           "baseline_prev_token_mean": float(np.mean(prev[1:])),
           "coverage_by_part_mean_layers": per_part, "parts": G["names"]}
    # --- prefetchable misses of the best honest policies at S=180 (re-simulated with probes)
    j, rows = summarize_sim(d)
    ranking = best_honest(rows)
    out["honest_ranking_s180"] = [(p, rows["%s@180" % p]["hit"]) for p in ranking]
    chosen = ["static_oracle"] + ranking[:3]
    if "hybrid_heldout" not in chosen:
        chosen.append("hybrid_heldout")
    out["probed_policies"] = chosen
    pf = {}
    jobs_all = {}
    with Pool(jobs) as pool:
        for pol in chosen:
            res = pool.map(_probe_worker, [(L, pol, S_DETAIL) for L in range(NL)], chunksize=1)
            res.sort(key=lambda x: x[0])
            miss = np.stack([r[1] for r in res])  # [NL][n][8] uint8
            jb = np.stack([r[2] for r in res])    # [NL][2][n] uint16 (bit r: predicted rank r not resident)
            jobs_all[pol] = (miss, jb)
            tot_miss = int(miss.sum())
            d1 = {"misses": tot_miss, "misses_per_token": tot_miss / n, "misses_layer0": int(miss[0].sum()),
                  "misses_layers_1_39": int(miss[1:].sum())}
            for v in (0, 1):
                for k in (8, 12, 16):
                    caught = 0
                    jobs_n = 0
                    needed_n = 0
                    for L in range(1, NL):
                        P = pred[v, L, :, :k].astype(np.int64)
                        oh = np.zeros((n, NE), bool)
                        np.put_along_axis(oh, P, True, axis=1)
                        pred_hit = np.take_along_axis(oh, ids[L].astype(np.int64), axis=1)
                        caught += int((pred_hit & (miss[L] == 1)).sum())
                        bits = jb[L, v] & np.uint16((1 << k) - 1)
                        jc = np.zeros(n, np.int64)
                        for r in range(k):
                            jc += (bits >> r) & 1
                        jobs_n += int(jc.sum())
                    d1["v%d_k%d" % (v, k)] = {
                        "caught": caught, "caught_frac_of_layers_1_39_misses": caught / max(1, int(miss[1:].sum())),
                        "caught_frac_of_all_misses": caught / max(1, tot_miss),
                        "prefetch_jobs_per_token": jobs_n / n,
                        "prefetch_precision": caught / max(1, jobs_n)}
            pf[pol] = d1
    out["prefetchable_s180"] = pf
    json.dump(out, open(os.path.join(d, "prediction.json"), "w"), indent=1)
    # save the compact inputs of the cost stage
    sav = {}
    for pol, (miss, jb) in jobs_all.items():
        sav[pol + "__miss"] = np.packbits(miss.astype(bool), axis=2, bitorder="little").reshape(NL, n)
        sav[pol + "__jobs"] = jb
    np.savez_compressed(os.path.join(d, "probe_s%d.npz" % S_DETAIL), **sav)
    print("pred: coverage (layers 1-39 mean):", {k: round(v, 4) for k, v in out["coverage_mean_layers_1_39"].items()})

# ---------------------------------------------------------------- stage cost


def serve_demand(n_dem, need, link_free, cpu_on, c_cpu):
    """greedy earliest-finish assignment of n_dem demand misses to the PCIe link (zero-copy reads, 63 us)
    and, if cpu_on, the CPU lane (c_cpu each, plus one handshake). Returns (ready_time, new_link_free, n_cpu)."""
    ready = need
    cpu_free = need
    used_cpu = 0
    for _ in range(n_dem):
        f_p = max(need, link_free) + COST_ZEROCOPY
        if cpu_on:
            f_c = cpu_free + c_cpu + (CPU_HANDSHAKE if used_cpu == 0 else 0.0)
            if f_c < f_p:
                cpu_free = f_c
                used_cpu += 1
                ready = max(ready, f_c)
                continue
        link_free = f_p
        ready = max(ready, f_p)
    return ready, link_free, used_cpu


def des_token(nmiss, jobbits, needbits, variant, k, tau, alpha, cpu_on, c_cpu):
    """One token through 40 layers. nmiss[j]: true misses of layer j; jobbits[j]/needbits[j]: bit r = predicted rank r
    is non-resident / is non-resident and truly needed. variant None: no prefetch.
    Returns (stall, token time, link busy time, cpu experts)."""
    t = 0.0
    link_free = 0.0
    queue = []  # FIFO of [issue time, target layer, needed, finish time]
    finished = {}  # target layer -> jobs that started (and therefore complete)
    busy = 0.0
    stall = 0.0
    n_cpu = 0
    mask_k = (1 << k) - 1
    for j in range(NL):
        start = t
        if variant is not None:
            tgt = j if variant == 0 else j + 1
            if 1 <= tgt < NL:
                jb = jobbits[tgt] & mask_k
                nb = needbits[tgt]
                for r in range(k):
                    if (jb >> r) & 1:
                        queue.append([start, tgt, (nb >> r) & 1, None])
        need = start + alpha * tau
        # prefetch copies that can start before this layer's MoE needs its experts (an in-flight copy finishes first)
        while queue:
            q = queue[0]
            st = max(q[0], link_free)
            if st >= need:
                break
            link_free = st + COST_COPY
            busy += COST_COPY
            q[3] = link_free
            queue.pop(0)
            finished.setdefault(q[1], []).append(q)
        ready = need
        n_need_pf = 0
        for q in finished.pop(j, []):
            if q[2]:
                n_need_pf += 1
                ready = max(ready, q[3])
        # copies for this layer that never started are dropped; the experts they would have brought become demand misses
        queue = [q for q in queue if q[1] != j]
        n_dem = max(0, nmiss[j] - n_need_pf)
        if n_dem:
            r2, link_free, uc = serve_demand(n_dem, need, link_free, cpu_on, c_cpu)
            busy += (n_dem - uc) * COST_ZEROCOPY
            ready = max(ready, r2)
            n_cpu += uc
        stall += ready - need
        t = ready + (1 - alpha) * tau
    return stall, t, busy, n_cpu



def _des_worker(args):
    pol, variant, k, tau, alpha, cpu_on, c_cpu, stride = args
    z = np.load(os.path.join(G["dir"], "probe_s%d.npz" % S_DETAIL))
    miss = np.unpackbits(z[pol + "__miss"].reshape(NL, -1, 1), axis=2, bitorder="little")[:, :, :K]  # [NL][n][8]
    jb = z[pol + "__jobs"]
    n = miss.shape[1]
    nmiss_all = miss.sum(2).astype(np.int64)  # [NL][n]
    # needed bits: predicted rank r is a job and is among the true experts
    need_all = np.zeros((NL, n), np.uint32)
    if variant is not None:
        pred = G["pred"]
        ids = G["ids"]
        for L in range(1, NL):
            P = pred[variant, L].astype(np.int16)
            T = ids[L].astype(np.int16)
            in_true = (P[:, :, None] == T[:, None, :]).any(2)  # [n][16]
            bits = np.zeros(n, np.uint32)
            for r in range(16):
                bits |= (in_true[:, r].astype(np.uint32) << r)
            need_all[L] = bits & jb[L, variant].astype(np.uint32)
    tot_stall = 0.0
    tot_time = 0.0
    tot_busy = 0.0
    tot_cpu = 0
    stalls = []
    toks = range(0, n, stride)
    for t in toks:
        nm = nmiss_all[:, t].tolist()
        jbits = jb[:, variant, t].tolist() if variant is not None else None
        nbits = need_all[:, t].tolist()
        s, tt, b, uc = des_token(nm, jbits, nbits, variant, k, tau, alpha, cpu_on, c_cpu)
        stalls.append(s)
        tot_stall += s
        tot_time += tt
        tot_busy += b
        tot_cpu += uc
    m = len(toks)
    st = np.array(stalls)
    return {"policy": pol, "variant": variant, "k": k, "tau": tau, "alpha": alpha, "cpu": cpu_on, "c_cpu": c_cpu, "tokens": m,
            "stall_us_mean": tot_stall / m, "stall_us_p50": float(np.percentile(st, 50)), "stall_us_p99": float(np.percentile(st, 99)),
            "token_time_us_mean": tot_time / m, "link_busy_us_per_token": tot_busy / m, "cpu_experts_per_token": tot_cpu / m,
            "misses_per_token": float(nmiss_all[:, ::stride].sum() / m)}


def stage_cost(d, jobs, stride):
    G["dir"] = d
    ids, _ = load_routing(d)
    G["ids"] = ids
    G["pred"] = load_predict(d, ids.shape[1])
    pj = json.load(open(os.path.join(d, "prediction.json")))
    honest = [p for p in pj["probed_policies"] if p != "static_oracle"]
    pols = [honest[0], "static_oracle"]
    if "hybrid_heldout" in honest and "hybrid_heldout" not in pols:
        pols.append("hybrid_heldout")
    taus = [110.0, 170.0, 250.0]
    alpha = 0.5
    tasks = []
    for pol in pols:
        for tau in (taus if pol == honest[0] else taus[:1]):
            for cpu_on, c_cpu in ((False, 0.0), (True, COST_CPU_READ), (True, 2 * COST_CPU_READ)):
                if not cpu_on or True:
                    tasks.append((pol, None, 0, tau, alpha, cpu_on, c_cpu, stride))
            for variant in (0, 1):
                for k in (8, 12, 16):
                    for cpu_on, c_cpu in ((False, 0.0), (True, COST_CPU_READ), (True, 2 * COST_CPU_READ)):
                        tasks.append((pol, variant, k, tau, alpha, cpu_on, c_cpu, stride))
    t0 = time.time()
    with Pool(jobs) as pool:
        res = pool.map(_des_worker, tasks, chunksize=1)
    out = {"S": S_DETAIL, "assumptions": {
        "zero_copy_us": COST_ZEROCOPY, "copy_us": COST_COPY, "cpu_read_us_per_expert": COST_CPU_READ,
        "cpu_us_per_expert_estimates": [COST_CPU_READ, 2 * COST_CPU_READ], "cpu_handshake_us": CPU_HANDSHAKE,
        "alpha_mixer_fraction_of_layer": alpha, "tau_us_options": taus, "token_stride": stride},
        "results": res, "seconds": time.time() - t0}
    json.dump(out, open(os.path.join(d, "cost.json"), "w"), indent=1)
    print("cost: %d configurations in %.0f s" % (len(res), time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["skew", "sim", "pred", "cost", "all"])
    ap.add_argument("--dir", default="bench/results/m2.3")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--stride", type=int, default=1, help="cost stage: simulate every STRIDE-th token")
    a = ap.parse_args()
    st = ["skew", "sim", "pred", "cost"] if a.stage == "all" else [a.stage]
    for s in st:
        if s == "skew":
            stage_skew(a.dir)
        elif s == "sim":
            stage_sim(a.dir, a.jobs)
        elif s == "pred":
            stage_pred(a.dir, a.jobs)
        elif s == "cost":
            stage_cost(a.dir, a.jobs, a.stride)


if __name__ == "__main__":
    main()
