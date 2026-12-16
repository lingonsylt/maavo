#!/usr/bin/env python3
"""M7.15 diagnostic: how tight must a screening bound be? For every evaluated position, the number of vocabulary rows
whose (reference) logit lies within delta of the top-1 logit and of the 20th logit. A screen with a uniform radius R
keeps at least the rows within 2R of the K-th logit, so this gives the candidate count any design with that radius
would have (a lower bound on it). Also: median and p10 over rows of each design's radius R at a sample of positions.

Usage: scripts/study/m715_py.sh scripts/study/m715_margin.py <gguf shard1> <dump dir> <analysis dir>
"""
import os
import sys
import json

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import m715_headscreen as H  # noqa: E402

DELTAS = (0.25, 0.5, 1, 2, 4, 8, 16)


def main():
    gpath, ddir, odir = sys.argv[1], sys.argv[2], sys.argv[3]
    r = H.gguf.GGUFReader(gpath)
    HR = np.asarray([t for t in r.tensors if t.name == "output.weight"][0].data)
    V = HR.shape[0]
    Xraw, tags, pos, seqid = H.load_dumps(ddir)
    Xt = H.quant2(Xraw)
    train = np.array([t.startswith("tf_") for t in tags]) & (pos >= H.T_EVAL_MAX)
    Xe = Xt[~train]
    P = Xe.shape[0]
    X32 = Xe.astype(np.float32)
    top = np.load(os.path.join(odir, "counts.npz"))["top_ex"]  # [P,20] sorted descending
    t1, t20 = top[:, 0], top[:, 19]
    c1 = {d: np.zeros(P, np.int64) for d in DELTAS}
    c20 = {d: np.zeros(P, np.int64) for d in DELTAS}
    # radius sample: 64 positions spread over the set
    samp = np.linspace(0, P - 1, 64).astype(int)
    bz = np.load(os.path.join(odir, "bases.npz"))
    Rs = {}
    for ci, r0 in enumerate(range(0, V, H.CHUNK)):
        q, sc, d = H.q6k_parse(np.ascontiguousarray(HR[r0:r0 + H.CHUNK]))
        S16 = H.q6k_scale(sc, d)
        W = (S16.repeat(16, axis=1) * (q.astype(np.float32) - 32)).astype(np.float32)
        L = X32 @ W.T
        for dl in DELTAS:
            c1[dl] += (L >= (t1 - dl)[:, None]).sum(axis=1)
            c20[dl] += (L >= (t20 - dl)[:, None]).sum(axis=1)
        if ci % 8 == 0:   # radius statistics on every 8th chunk (rows are in token-id order, no structure assumed)
            xs = Xe[samp]
            # bits designs
            for b in (2, 3, 4):
                c = (2 ** (6 - b) - 1) / 2.0
                hi = (q >> (6 - b)).astype(np.float32) * (2 ** (6 - b))
                Es = W - S16.repeat(16, axis=1) * (hi + np.float32(c - 32))
                hold = np.abs(xs.reshape(len(samp), 128, 16)).sum(axis=2) @ (np.abs(S16) * c).T
                en = np.sqrt((Es.reshape(-1, 8, 256).astype(np.float64) ** 2).sum(axis=2))
                cs = np.sqrt((xs.reshape(len(samp), 8, 256) ** 2).sum(axis=2)) @ en.T
                Rs.setdefault("bits%d" % b, []).append(np.minimum(hold, cs).ravel())
            for bn, B in (("Vx", bz["Vx"]), ("Vw", bz["Vw"])):
                for k in (64, 128, 256, 512):
                    Vk = B[:, :k]
                    z = xs @ Vk
                    xi = np.linalg.norm(xs - z @ Vk.T, axis=1)
                    cf = (W @ Vk.astype(np.float32)).astype(np.float64)
                    rho = np.linalg.norm(W - cf @ Vk.T, axis=1)
                    Rs.setdefault("pca_%s_%d" % (bn, k), []).append(np.outer(xi, rho).ravel())
        if ci % 20 == 0:
            print(f"chunk {ci}", flush=True)

    def st(a):
        a = np.asarray(a, np.float64)
        return dict(mean=float(a.mean()), p10=float(np.percentile(a, 10)), p50=float(np.percentile(a, 50)),
                    p99=float(np.percentile(a, 99)), max=float(a.max()))
    res = dict(P=int(P), within_top1={str(d): st(c1[d]) for d in DELTAS}, within_top20={str(d): st(c20[d]) for d in DELTAS},
               radius={n: st(np.concatenate(v)) for n, v in Rs.items()})
    with open(os.path.join(odir, "margin.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
