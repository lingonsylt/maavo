#!/usr/bin/env python3
"""M7.15: lossless output-head screening study (CPU only).

Reads the head inputs dumped by maavo-headscreen-dump (bench/results/m7.15/dump/*.x), quantizes them exactly as
the engine does (two-term int8 per 32-block, src/kernels/hip/gemv_common.h), dequantizes output.weight (Q6_K) from the
GGUF, and for several sketch designs counts the candidate rows a screening pass leaves for an exact top-K
(K = 1: greedy argmax, K = 20: the top_k 20 sampler).

Every design gives, per row r and position p, a sketch logit s and a radius R with |L - s| <= R, where L is the
exact real-valued logit of the engine's inputs (dequantized Q6_K row times the two-term activation). Candidates
are rows with s + R >= (K-th largest s - R). The exact top-K is always inside (proof in the report).

Usage: OPENBLAS_NUM_THREADS=4 python3 scripts/study/m715_headscreen.py <gguf shard1> <dump dir> <out dir>
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import glob
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../ref/llama.cpp/gguf-py"))
import gguf  # noqa: E402  (MIT, only the reader is used)

E = 2048
KS = (1, 20)
CHUNK = 2048
T_EVAL_MAX = 1000  # teacher-forced positions < this are evaluated, >= this train the PCA basis


# ----------------------------------------------------------------------------------------------- inputs
def load_dumps(ddir):
    X, tags, pos, seqid = [], [], [], []
    files = sorted(glob.glob(os.path.join(ddir, "*.x")))
    for si, f in enumerate(files):
        name = os.path.basename(f)[:-2]
        x = np.fromfile(f, dtype=np.float32).reshape(-1, E)
        meta = np.loadtxt(f[:-2] + ".tsv", skiprows=1, dtype=np.int64, ndmin=2)
        assert meta.shape[0] == x.shape[0], f
        X.append(x)
        tags += [name] * x.shape[0]
        pos.append(meta[:, 1])
        seqid += [si] * x.shape[0]
    return np.concatenate(X), np.array(tags), np.concatenate(pos), np.array(seqid)


def quant2(x):
    """Engine two-term int8 activation (pk_quant.h / quantize_x.hip), F32 arithmetic; returns the exact value
    q1*d1 + q2*d2 as float64 (what the integer dot products multiply)."""
    xb = x.reshape(x.shape[0], -1, 32).astype(np.float32)
    amax = np.abs(xb).max(axis=2, keepdims=True)
    d1 = (amax / np.float32(127)).astype(np.float32)
    with np.errstate(divide="ignore"):
        id1 = np.where(amax > 0, np.float32(127) / amax, np.float32(0)).astype(np.float32)
    q1 = np.rint(xb * id1).astype(np.float32)
    r = (xb - (q1 * d1).astype(np.float32)).astype(np.float32)
    rmax = np.abs(r).max(axis=2, keepdims=True)
    d2 = (rmax / np.float32(127)).astype(np.float32)
    with np.errstate(divide="ignore"):
        id2 = np.where(rmax > 0, np.float32(127) / rmax, np.float32(0)).astype(np.float32)
    q2 = np.rint(r * id2).astype(np.float32)
    assert np.abs(q1).max() <= 127 and np.abs(q2).max() <= 127
    xt = q1.astype(np.float64) * d1 + q2.astype(np.float64) * d2
    return xt.reshape(x.shape[0], E)


# ----------------------------------------------------------------------------------------------- Q6_K
def q6k_parse(raw):
    """raw: [rows, 1680] uint8 -> q [rows, 2048] uint8 (0..63), sc [rows, 128] int8 (scale of element i is i//16),
    d [rows, 8] float32."""
    rows = raw.shape[0]
    b = raw.reshape(rows, 8, 210)
    ql, qh = b[:, :, 0:128], b[:, :, 128:192]
    sc = b[:, :, 192:208].view(np.int8)
    d = b[:, :, 208:210].copy().view(np.float16).astype(np.float32).reshape(rows, 8)
    q = np.empty((rows, 8, 256), np.uint8)
    for n in range(2):
        L = ql[:, :, 64 * n:64 * n + 64]
        H = qh[:, :, 32 * n:32 * n + 32]
        o = 128 * n
        q[:, :, o + 0:o + 32] = (L[:, :, 0:32] & 0xF) | ((H & 3) << 4)
        q[:, :, o + 32:o + 64] = (L[:, :, 32:64] & 0xF) | (((H >> 2) & 3) << 4)
        q[:, :, o + 64:o + 96] = (L[:, :, 0:32] >> 4) | (((H >> 4) & 3) << 4)
        q[:, :, o + 96:o + 128] = (L[:, :, 32:64] >> 4) | (((H >> 6) & 3) << 4)
    return q.reshape(rows, 2048), sc.reshape(rows, 128), d


def q6k_scale(sc, d):
    """per 16-element sub-block weight scale d*sc, [rows, 128] float32 (exact: f16 * int8 fits f32)."""
    return (np.repeat(d, 16, axis=1) * sc.astype(np.float32)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- designs
class Design:
    def __init__(self, name, bytes_per_row, shared_bytes=0):
        self.name, self.bytes_per_row, self.shared_bytes = name, bytes_per_row, shared_bytes


def main():
    gpath, ddir, odir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(odir, exist_ok=True)
    t0 = time.time()
    r = gguf.GGUFReader(gpath)
    head = [t for t in r.tensors if t.name == "output.weight"][0]
    assert head.tensor_type.name == "Q6_K"
    HR = np.asarray(head.data)  # [V, 1680] memmap
    V = HR.shape[0]
    row_bytes = HR.shape[1]
    print(f"head {head.tensor_type.name} rows {V} row bytes {row_bytes} total {V * row_bytes}", flush=True)

    # check the parser against gguf-py's dequantizer on a few rows
    q, sc, d = q6k_parse(np.ascontiguousarray(HR[:64]))
    W0 = (q6k_scale(sc, d).repeat(16, axis=1) * (q.astype(np.float32) - 32)).astype(np.float32)
    Wref = gguf.quants.dequantize(np.ascontiguousarray(HR[:64]), gguf.GGMLQuantizationType.Q6_K).reshape(64, E)
    assert np.array_equal(W0, Wref.astype(np.float32)), "Q6_K parse mismatch"

    Xraw, tags, pos, seqid = load_dumps(ddir)
    Xt = quant2(Xraw)  # float64 [P, E]
    is_tf = np.array([t.startswith("tf_") for t in tags])
    train = is_tf & (pos >= T_EVAL_MAX)
    ev = ~train
    Xe = Xt[ev]
    tag_e, pos_e, seq_e = tags[ev], pos[ev], seqid[ev]
    P = Xe.shape[0]
    print(f"positions: {Xt.shape[0]} total, {P} evaluated, {train.sum()} train (PCA basis)", flush=True)
    Xe32 = Xe.astype(np.float32)

    # windows of 3 consecutive evaluated positions of one sequence (verify-pass proxy, N = 3)
    win = []
    i = 0
    while i + 2 < P:
        if seq_e[i] == seq_e[i + 2] and pos_e[i + 2] == pos_e[i] + 2:
            win.append(i)
            i += 3
        else:
            i += 1
    win = np.array(win)
    print(f"N=3 windows: {len(win)}", flush=True)

    # ---- bases: V_x from the training hidden states, V_w from W^T W ----------------------------------------
    bpath = os.path.join(odir, "bases.npz")
    if os.path.exists(bpath):
        bz = np.load(bpath)
        Vx, ex, Vw, ew, G = bz["Vx"], bz["ex"], bz["Vw"], bz["ew"], bz["G"]
    else:
        Ct = Xt[train].T @ Xt[train]
        ex, Vx = np.linalg.eigh(Ct)
        Vx = Vx[:, ::-1].copy()
        ex = ex[::-1]
        G = np.zeros((E, E), np.float64)
        for r0 in range(0, V, CHUNK):
            q, sc, d = q6k_parse(np.ascontiguousarray(HR[r0:r0 + CHUNK]))
            W = q6k_scale(sc, d).repeat(16, axis=1) * (q.astype(np.float32) - 32)
            G += (W.T @ W).astype(np.float64)
        ew, Vw = np.linalg.eigh(G)
        Vw = Vw[:, ::-1].copy()
        ew = ew[::-1]
        np.savez(bpath, Vx=Vx, ex=ex, Vw=Vw, ew=ew, G=G)
    print(f"bases done {time.time() - t0:.0f} s", flush=True)
    ranks = (64, 128, 256, 512)
    energy = {}
    for k in ranks:
        resid_x = np.linalg.norm(Xe - (Xe @ Vx[:, :k]) @ Vx[:, :k].T, axis=1) / np.linalg.norm(Xe, axis=1)
        energy[k] = dict(x_resid_rel_Vx_mean=float(resid_x.mean()), x_resid_rel_Vx_max=float(resid_x.max()),
                         W_energy_Vw=float(ew[:k].sum() / ew.sum()), W_energy_Vx=float(np.einsum("ij,ij->", Vx[:, :k], G @ Vx[:, :k]) / ew.sum()))
    print(json.dumps(energy, indent=1), flush=True)

    # per-position activation quantities (layout [P, rows] below: positions are rows, so partitions are contiguous)
    xl1_sub = np.abs(Xe.reshape(P, 128, 16)).sum(axis=2).astype(np.float32)     # [P,128]
    xl2_blk = np.sqrt((Xe.reshape(P, 8, 256) ** 2).sum(axis=2)).astype(np.float32)  # [P,8]
    proj = {}
    for bn, B in (("Vx", Vx), ("Vw", Vw)):
        for k in ranks:
            Vk = B[:, :k]
            z = Xe @ Vk                                                       # [P,k] float64
            xi = np.linalg.norm(Xe - z @ Vk.T, axis=1)                        # ||(I-P)x||
            proj[(bn, k)] = (Vk.astype(np.float32), z.astype(np.float32), np.abs(z).astype(np.float32), xi.astype(np.float32))

    designs = []
    for b in (2, 3, 4):
        designs.append(("bits%d" % b, b))
    for bn in ("Vx", "Vw"):
        for k in ranks:
            designs.append(("pca_%s_%d" % (bn, k), (bn, k)))
    names = [n for n, _ in designs]

    def chunk_bounds(r0):
        """returns the reference logits [P, rows] (F32 GEMM) and a generator of (name, s, R), each [P, rows] float32,
        for rows [r0, r0+CHUNK)."""
        q, sc, d = q6k_parse(np.ascontiguousarray(HR[r0:r0 + CHUNK]))
        S16 = q6k_scale(sc, d)                                               # [rows,128]
        W = (S16.repeat(16, axis=1) * (q.astype(np.float32) - 32)).astype(np.float32)
        L = Xe32 @ W.T
        return L, gen(q, S16, W)

    def gen(q, S16, W):
        for name, prm in designs:
            if name.startswith("bits"):
                b = prm
                s_ = 6 - b
                c = (2 ** s_ - 1) / 2.0
                hi = (q >> s_).astype(np.float32) * (2 ** s_)
                Ws = (S16.repeat(16, axis=1) * (hi + np.float32(c - 32))).astype(np.float32)
                Es = W - Ws                                                    # exact residual (|.| <= c*|d sc|)
                s = Xe32 @ Ws.T
                hold = xl1_sub @ (np.abs(S16) * np.float32(c)).T               # Hoelder per 16-sub-block
                en = np.sqrt((Es.reshape(-1, 8, 256).astype(np.float64) ** 2).sum(axis=2)).astype(np.float32)
                cs = xl2_blk @ en.T                                            # Cauchy-Schwarz per 256-block
                R = np.minimum(hold, cs)
            else:
                Vk, z, az, xi = proj[prm]
                cf = W @ Vk                                                    # [rows,k] coefficients
                U = cf.astype(np.float16).astype(np.float32)                   # stored sketch (fp16)
                rho = np.linalg.norm((W - cf @ Vk.T).astype(np.float64), axis=1).astype(np.float32)  # ||(I-P) w_r||
                s = z @ U.T
                R = az @ np.abs(cf - U).T + np.outer(xi, rho)
            yield name, s, R

    # ---- pass 1: K-th largest lower bound per design and position; exact top-K threshold -----------------------
    KM = max(KS)
    top_lo = {n: np.full((P, KM), -np.inf, np.float32) for n in names}
    top_ex = np.full((P, KM), -np.inf, np.float32)
    nchunks = (V + CHUNK - 1) // CHUNK
    prof = os.environ.get("M715_PROFILE") == "1"
    for ci, r0 in enumerate(range(0, V, CHUNK)):
        tc = time.time()
        L, out = chunk_bounds(r0)
        top_ex = np.partition(np.concatenate([top_ex, L], axis=1), -KM, axis=1)[:, -KM:]
        for n, s, R in out:
            s -= R
            top_lo[n] = np.partition(np.concatenate([top_lo[n], s], axis=1), -KM, axis=1)[:, -KM:]
        if ci % 10 == 0 or prof:
            print(f"pass 1 chunk {ci}/{nchunks} {time.time() - t0:.0f} s (chunk {time.time() - tc:.1f} s)", flush=True)
        if prof and ci == 1:
            return
    top_ex = -np.sort(-top_ex, axis=1)
    thr = {n: {K: -np.sort(-top_lo[n], axis=1)[:, K - 1] for K in KS} for n in names}
    ex_thr = {K: top_ex[:, K - 1] for K in KS}

    # ---- pass 2: candidate counts, N=3 union, validity --------------------------------------------------------
    cnt = {n: {K: np.zeros(P, np.int64) for K in KS} for n in names}
    ucnt = {n: {K: np.zeros(len(win), np.int64) for K in KS} for n in names}
    viol = {n: 0 for n in names}
    miss = {n: {K: 0 for K in KS} for n in names}
    minmargin = {n: np.inf for n in names}
    for ci, r0 in enumerate(range(0, V, CHUNK)):
        L, out = chunk_bounds(r0)
        for n, s, R in out:
            # L is an F32 GEMM of the same inputs; its own rounding error is far below the margins reported
            m = np.minimum(L - (s - R), (s + R) - L)
            minmargin[n] = min(minmargin[n], float(m.min()))
            viol[n] += int((m < 0).sum())
            s += R                                                             # upper bound
            for K in KS:
                cand = s >= thr[n][K][:, None]
                cnt[n][K] += cand.sum(axis=1)
                miss[n][K] += int(((L >= ex_thr[K][:, None]) & ~cand).sum())
                if len(win):
                    u = cand[win] | cand[win + 1] | cand[win + 2]
                    ucnt[n][K] += u.sum(axis=1)
        if ci % 10 == 0:
            print(f"pass 2 chunk {ci}/{nchunks} {time.time() - t0:.0f} s", flush=True)

    # exact top-20 structure (for context): gaps
    gap12 = top_ex[:, 0] - top_ex[:, 1]
    gap1_20 = top_ex[:, 0] - top_ex[:, 19]

    def st(a):
        a = np.asarray(a, np.float64)
        return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)), p90=float(np.percentile(a, 90)),
                    p99=float(np.percentile(a, 99)), max=float(a.max()), min=float(a.min()))

    groups = {"all": np.ones(P, bool)}
    for t in sorted(set(tag_e)):
        groups[t] = tag_e == t
    groups["gen_all"] = np.array([t.startswith("gen_") for t in tag_e])
    groups["tf_all"] = np.array([t.startswith("tf_") for t in tag_e])
    res = dict(V=int(V), row_bytes=int(row_bytes), P=int(P), n_train=int(train.sum()), windows=int(len(win)),
               energy=energy, logit_gap_top1_top2=st(gap12), logit_gap_top1_top20=st(gap1_20),
               top1_logit=st(top_ex[:, 0]), designs={})
    for n in names:
        dres = dict(violations=viol[n], min_margin=minmargin[n],
                    missed_true_topk={str(K): miss[n][K] for K in KS}, groups={})
        for g, msk in groups.items():
            dres["groups"][g] = {str(K): st(cnt[n][K][msk]) for K in KS}
        if len(win):
            dres["union3"] = {str(K): st(ucnt[n][K]) for K in KS}
        res["designs"][n] = dres
    with open(os.path.join(odir, "headscreen.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(odir, "counts.npz"), tags=tag_e, pos=pos_e,
                        **{f"{n}_K{K}": cnt[n][K] for n in names for K in KS},
                        **{f"{n}_K{K}_u3": ucnt[n][K] for n in names for K in KS}, top_ex=top_ex)
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
