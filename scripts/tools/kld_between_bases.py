#!/usr/bin/env python3
"""KL divergence between two llama-perplexity --kl-divergence-base files (same tokens/chunking).

Usage: python3 -I scripts/tools/kld_between_bases.py BASE_A.kld BASE_B.kld [--chunks N] [--tsv OUT]
Computes, per scored position, KL(A || B) where both rows are decoded from the quantised log-probs
(logp = scale * q + min_log_prob) and B is re-normalised with a log-softmax. Used as a noise-floor
calibration: how far apart two llama.cpp backends/placements are on the same weights.
"""
import argparse, struct, sys
import numpy as np

def header(f):
    assert f.read(8) == b"_logits_"
    n_ctx, n_vocab, n_chunk = struct.unpack("<3i", f.read(12))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype="<i4").reshape(n_chunk, n_ctx)
    return n_ctx, n_vocab, n_chunk, toks, 8 + 12 + 4 * n_ctx * n_chunk

def decode(rows, n_vocab):
    # rows: [r, nv] uint16 -> float32 logp [r, n_vocab]
    hdr = np.ascontiguousarray(rows[:, :4]).view("<f4")      # [r, 2]
    q = rows[:, 4:4 + n_vocab].astype(np.float32)
    return q * hdr[:, 0:1] + hdr[:, 1:2]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--chunks", type=int, default=-1)
    ap.add_argument("--tsv")
    ar = ap.parse_args()
    fa, fb = open(ar.a, "rb"), open(ar.b, "rb")
    na, va, ca, ta, oa = header(fa); nb, vb, cb, tb, ob = header(fb)
    assert (na, va) == (nb, vb), "different n_ctx / n_vocab"
    n_chunk = min(ca, cb) if ar.chunks < 0 else min(ar.chunks, ca, cb)
    assert np.array_equal(ta[:n_chunk], tb[:n_chunk]), "token streams differ"
    nv = 2 * ((va + 1) // 2) + 4
    n_sc = na - 1 - na // 2
    ma = np.memmap(ar.a, dtype="<u2", mode="r", offset=oa)
    mb = np.memmap(ar.b, dtype="<u2", mode="r", offset=ob)
    allk, same = [], []
    out = open(ar.tsv, "w") if ar.tsv else None
    if out: out.write("chunk\tposition\tkld\tsame_top1\n")
    print("chunk  mean KLD    p99 KLD     max KLD   top1 %")
    for c in range(n_chunk):
        ks, ss = [], []
        base = c * n_sc * nv
        for r0 in range(0, n_sc, 64):
            r1 = min(n_sc, r0 + 64)
            ra = ma[base + r0 * nv: base + r1 * nv].reshape(r1 - r0, nv)
            rb = mb[base + r0 * nv: base + r1 * nv].reshape(r1 - r0, nv)
            la = decode(ra, va).astype(np.float64); lb = decode(rb, va).astype(np.float64)
            lb = lb - (lb.max(1, keepdims=True) + np.log(np.exp(lb - lb.max(1, keepdims=True)).sum(1, keepdims=True)))
            k = (np.exp(la) * (la - lb)).sum(1)
            ks.append(k); ss.append(la.argmax(1) == lb.argmax(1))
        k = np.concatenate(ks); s = np.concatenate(ss)
        allk.append(k); same.append(s)
        print(f"{c+1:5d} {k.mean():10.6f} {np.percentile(k, 99):10.6f} {k.max():10.6f} {100 * s.mean():8.3f}", flush=True)
        if out:
            for i in range(len(k)): out.write(f"{c}\t{na // 2 + i}\t{k[i]:.9g}\t{int(s[i])}\n")
    k = np.concatenate(allk); s = np.concatenate(same)
    print(f"overall: n={len(k)} mean KLD {k.mean():.6f}  p99 {np.percentile(k, 99):.6f}  p99.9 {np.percentile(k, 99.9):.6f}  median {np.median(k):.6f}  max {k.max():.6f}  top-1 agreement {100 * s.mean():.4f} %")

if __name__ == "__main__":
    main()
