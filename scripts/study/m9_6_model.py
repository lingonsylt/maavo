#!/usr/bin/env python3
"""M9.6 model of a hybrid CPU+GPU expert lane for short prefill chunks, driven by (a) the measured CPU cost per expert (batch A/B output of m9_6_measure_*.sh)
and (b) real routing: bench/results/m2.3/ref-f32 (teacher-forced 40,960-token corpus, 40 layers, top-8 ids per token), which is prompt-like (prefill) routing.
Usage: python3 -I m9_6_model.py <batchA.txt> [<batchB.txt>]
Nothing here is measured on the GPU: the GPU side enters only through the parameters listed at the top (measured floors from M10.1, PCIe rates from M0.2 / M10.1)."""
import json, re, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2] / "bench/results/m2.3/ref-f32"
META = json.load(open(R / "routing.json"))
BIN = np.fromfile(R / "routing.bin", dtype=np.uint8)
NL, K, NE = 40, 8, 256
ids = np.zeros((NL, 40960, K), dtype=np.int16)
for r in META["records"]:
    if r["layer"] >= NL: continue
    n, p0 = r["n"], r["sequence"] * 4096 + r["pos0"]   # 10 independent 4096-token texts (KL chunks)
    ids[r["layer"], p0:p0 + n] = BIN[r["ids_offset"]: r["ids_offset"] + n * K * 4].view(np.int32).reshape(n, K)

PCIE_US = 1703936 / 28.4e9 * 1e6        # 60.0 us per expert record at 28.4 GB/s (M0.2: 256 MiB H2D at 28.4 GB/s; zero-copy 63 us per 1.7 MB expert)
HALF = 20480

def parse_cpu(path, threads=6):
    """aggregate microseconds per expert (all `threads` threads busy on different experts), terms = 2, indexed by tokens per expert."""
    t = {}
    for ln in open(path):
        m = re.match(r"tput terms=2 T=(\d+) threads=%d experts.*?([\d.]+) us/expert aggregate" % threads, ln)
        if m: t[int(m.group(1))] = float(m.group(2))
    return t

def cpu_us(n, tab):
    """aggregate us per expert for n tokens: measured at 1, 2, 4, 8; linear in between, linear extrapolation with the 4 -> 8 slope above 8."""
    xs = sorted(tab)
    if n <= xs[-1]: return float(np.interp(n, xs, [tab[x] for x in xs]))
    s = (tab[xs[-1]] - tab[xs[-2]]) / (xs[-1] - xs[-2])
    return tab[xs[-1]] + s * (n - xs[-1])

def chunks(c):
    for s in range(HALF, 40960 - c + 1, c): yield s

def analyse(c, S, tab, fixed_us, G_ms, pol):
    """pol 'static': resident set = top-S experts of the first half of the corpus (held-out profile); returns per-policy results for staged counts."""
    out = {}
    stats = {"nr": [], "touched": [], "hist": np.zeros(6)}
    res = []
    prof = np.zeros((NL, NE), dtype=np.int64)
    for l in range(NL): prof[l] = np.bincount(ids[l, :HALF].ravel(), minlength=NE)
    order = np.argsort(-prof, axis=1)                       # popularity order per layer
    resident = np.zeros((NL, NE), dtype=bool)
    for l in range(NL): resident[l, order[l, :S]] = True
    P_list = [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80]
    cpu_by_P = {P: [] for P in P_list}; touched_cnt = []; nr_cnt = []; hist = np.zeros(7)
    edges = [1, 2, 3, 5, 9, 17]   # n_e classes: 1, 2, 3-4, 5-8, 9-16, >16
    nchunks = 0
    for s0 in chunks(c):
        nchunks += 1
        for l in range(NL):
            cnt = np.bincount(ids[l, s0:s0 + c].ravel(), minlength=NE)
            nr = ~resident[l]
            tn = nr & (cnt > 0)
            touched_cnt.append(tn.sum()); nr_cnt.append(nr.sum())
            for e in np.nonzero(tn)[0]: hist[np.searchsorted(edges, cnt[e], side="right") - 1] += 1
            # staged: the top-P non-resident by held-out popularity; the CPU takes the touched non-resident rest
            nr_sorted = [e for e in order[l] if nr[e]]
            for P in P_list:
                rest = [e for e in nr_sorted[P:] if cnt[e] > 0]
                cpu_by_P[P].append(sum(cpu_us(int(cnt[e]), tab) for e in rest))
    return dict(nr=np.mean(nr_cnt), touched=np.mean(touched_cnt), hist=hist / hist.sum(), cpu={P: (np.mean(v), np.percentile(v, 95)) for P, v in cpu_by_P.items()}, P_list=P_list, nchunks=nchunks)

def lanes(c, S, tab, F_us, cpu_scale=1.0):
    """After the router of a layer is known (touched-only fetch): per-layer microseconds of (a) PCIe lane only, (b) CPU lane only, (c) best split of the touched
    non-resident experts between the two lanes (oracle k: the k experts with the fewest tokens go to the CPU), (d) the fixed rule 'CPU takes n_e <= 2'."""
    prof = np.zeros((NL, NE), dtype=np.int64)
    for l in range(NL): prof[l] = np.bincount(ids[l, :HALF].ravel(), minlength=NE)
    order = np.argsort(-prof, axis=1)
    resident = np.zeros((NL, NE), dtype=bool)
    for l in range(NL): resident[l, order[l, :S]] = True
    ra, rb, rc, rd, mm = [], [], [], [], []
    for s0 in chunks(c):
        for l in range(NL):
            cnt = np.bincount(ids[l, s0:s0 + c].ravel(), minlength=NE)
            n = np.sort(cnt[(~resident[l]) & (cnt > 0)])           # tokens per touched non-resident expert, ascending
            m = len(n); mm.append(m)
            cu = np.array([cpu_us(int(x), tab) * cpu_scale for x in n])
            pre = np.concatenate([[0.0], np.cumsum(cu)])
            ra.append(m * PCIE_US)
            rb.append(F_us + pre[-1] if m else 0.0)
            best = min(max((m - k) * PCIE_US, (F_us + pre[k]) if k else 0.0) for k in range(m + 1)) if m else 0.0
            rc.append(best)
            k2 = int((n <= 2).sum())
            rd.append(max((m - k2) * PCIE_US, (F_us + pre[k2]) if k2 else 0.0) if m else 0.0)
    return np.mean(mm), np.mean(ra), np.mean(rb), np.mean(rc), np.mean(rd)

if __name__ == "__main__":
    tab = parse_cpu(sys.argv[1])
    print("CPU aggregate us per expert at 6 threads (terms=2), idle GPU:", tab)
    if len(sys.argv) > 2:
        tabc = {}
        txt = open(sys.argv[2]).read().split("### ")
        for blk in txt:
            m = re.match(r"tput terms=2 T=(\d+) 6 threads\s+\[GPU zero-copy stream running\]", blk)
            if m:
                mm = re.search(r"us/expert aggregate", blk); v = re.search(r"([\d.]+) us/expert aggregate", blk)
                if v: tabc[int(m.group(1))] = float(v.group(1))
        print("same with a GPU zero-copy stream running:", tabc)
    for S in (177, 162):
        for c in (64, 128, 256):
            a = analyse(c, S, tab, 0, 0, "static")
            h = a["hist"]
            print(f"\nresident {S}/256 per layer, chunk {c} tokens ({a['nchunks']} chunks x 40 layers, held-out static profile): non-resident {a['nr']:.1f} per layer, of them touched by >=1 token {a['touched']:.1f}"
                  f"; touched non-resident experts by tokens routed: n=1 {h[0]*100:.0f}%, 2 {h[1]*100:.0f}%, 3-4 {h[2]*100:.0f}%, 5-8 {h[3]*100:.0f}%, 9-16 {h[4]*100:.0f}%, >16 {h[5]*100:.0f}%")
            print("  staged P (top-P non-resident by profile) | PCIe us/layer | CPU us/layer mean (p95), CPU threads busy, no overhead")
            for P in a["P_list"]:
                m, p95 = a["cpu"][P]
                print(f"  P={P:3d} | {P*PCIE_US:7.0f} | {m:7.0f} ({p95:7.0f})")

    F = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
    print(f"\n== after-router lanes, per layer, microseconds (mean over layers and chunks); fixed CPU-lane overhead F = {F:.0f} us per layer (D2H of the layer input, CPU x-quantisation, H2D of the result, sync: an assumption, see report)")
    print("   resident  chunk | touched non-resident | PCIe only | CPU only | best split | rule n<=2 -> CPU | extra ms per 40 layers: PCIe only / best split")
    for S in (177, 162):
        for c in (64, 128, 256):
            m, a, b, cc, d = lanes(c, S, tab, F)
            print(f"   {S:3d}      {c:4d}  | {m:5.1f} | {a:7.0f} | {b:7.0f} | {cc:7.0f} | {d:7.0f} | {40*a/1000:6.1f} / {40*cc/1000:6.1f}")
