#!/usr/bin/env python3
"""M3.8 step 1.3: tile-count audit of every phase type of the window kernel against the 60 workgroups.
Pure arithmetic on the tensor shapes of UD-IQ2_XXS (docs/spec, maavo-inspect) and the tiling formulas of src/kernels/hip/window_common.h
(rpt_of / job_rpt / kind_rpw, MoE gate/up tpp, MoE down 8-waves-per-expert). No GPU, no model read.
usage: m3_8_audit.py [--nwg 60]"""
import argparse, math

ap = argparse.ArgumentParser()
ap.add_argument("--nwg", type=int, default=60)
a = ap.parse_args()
NWG = a.nwg

# policy: (BE elements per block, LPB lanes per block)
POL = {"Q8_0": (32, 2), "Q4_K": (256, 8), "Q5_K": (256, 8), "Q6_K": (256, 4), "IQ4_XS": (256, 8), "IQ2_XXS": (256, 8), "IQ2_XS": (256, 8)}

def lrow(t, cols):
    be, lpb = POL[t]
    lanes = (cols // be) * lpb
    return 5 if lanes >= 32 else 4 if lanes >= 16 else 3 if lanes >= 8 else 2 if lanes >= 4 else 1 if lanes >= 2 else 0

def rpt(t, cols, rpw):
    """rows per tile of the window kernel: 8 waves x (32 >> lrow) row slots x RPW rows per wave"""
    if t in ("F32", "BF16"):
        return 8
    return 8 * (32 >> lrow(t, cols)) * rpw

# RPW per kind and N group (window_common.h: WRPW_*, WRPW2_*, WRPW4_*): N=1 / N=2 / N>=3
RPW = {"G1": (2, 2, 2), "G3": (1, 2, 2), "Q1": (1, 2, 2), "HEAD": (2, 2, 2), "A1": (1, 1, 1), "R": (1, 1, 1), "T": (1, 1, 1), "Q6": (1, 2, 2)}
def rpw_of(kind, n):
    return RPW[kind][0 if n == 1 else 1 if n == 2 else 2]

rows_out = []
def report(phase, jobs, kind, n, nw=NWG, note=""):
    """jobs: list of (name, type, rows, cols); tiles are the concatenation of the jobs' tiles (run_jobs_t), round-robin over nw workgroups"""
    tiles = 0
    desc = []
    for (nm, t, r, c) in jobs:
        rp = rpt(t, c, rpw_of(kind, n))
        nt = math.ceil(r / rp)
        tiles += nt
        desc.append(f"{nm}:{t} {r}x{c} rpt{rp} -> {nt}")
    rounds = math.ceil(tiles / nw)
    ideal = tiles / nw
    busy = min(tiles, nw)
    last = tiles - (rounds - 1) * nw if rounds >= 1 else 0
    rows_out.append((phase, n, "; ".join(desc), tiles, nw, busy, ideal, rounds, last, note))

for n in (1, 2, 3, 4):
    report("hc down (A1, attn/ffn)", [("down", "Q8_0", 260, 8192)], "A1", n)
    report("GDN qkvz + beta_alpha (G1)", [("qkvz", "Q4_K", 12288, 2048), ("ba", "Q8_0", 64, 2048)], "G1", n)
    report("GDN ssm_out (G3)", [("ssm_out", "Q6_K", 2048, 4096)], "G3", n)
    report("QSA q/k/v/idx (Q1)", [("q", "Q6_K", 8192, 2048), ("k", "Q6_K", 512, 2048), ("v", "Q6_K", 512, 2048), ("idx_k", "BF16", 128, 2048), ("idx_q", "BF16", 512, 2048)], "Q1", n)
    report("QSA o (Q6)", [("o", "Q6_K", 2048, 4096)], "Q6", n)
    report("router (R)", [("router", "F32", 256, 2048)], "R", n)
    report("shared gate/up (T), WGs 2N..", [("sh_gate", "Q8_0", 512, 2048), ("sh_up", "Q8_0", 512, 2048)], "T", n, nw=NWG - 2 * n)
    report("head output GEMV", [("output", "Q5_K", 248320, 2048)], "HEAD", n)
    report("shared down (in DN phase, run_jobs)", [("sh_down", "Q8_0", 2048, 512)], "T", n)

lines = []
lines.append("| phase | N | jobs: rows x cols, rows/tile -> tiles | tiles | WGs | busy WGs (round 1) | ideal rounds | rounds (max tiles of one WG) | WGs busy in last round |")
lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
for (ph, n, desc, tiles, nw, busy, ideal, rounds, last, note) in rows_out:
    lines.append(f"| {ph} | {n} | {desc} | {tiles} | {nw} | {busy} | {ideal:.2f} | {rounds} | {last} |")

# phases whose tile structure is not the generic run_jobs one
extra = []
def add(ph, n, desc, units, nw, rounds, ideal):
    extra.append(f"| {ph} | {n} | {desc} | {units} | {nw} | {min(units, nw)} | {ideal:.2f} | {rounds} | |")

for n in (1, 2, 3, 4):
    add("hc up + mix + quant (A2), 32-channel tiles", n, "64 tiles of 32 channels (4 streams x 32 = 128 virtual rows each), a2_phase", 64, NWG, math.ceil(64 / NWG), 64 / NWG)
for n, U in ((1, 8), (2, 13), (3, 17), (4, 20)):
    tpp = 512 // 8
    add("MoE gate/up, 8-row tiles (GU), measured mean union", n, f"U={U} experts x {tpp} tiles of 8 rows", U * tpp, NWG, math.ceil(U * tpp / NWG), U * tpp / NWG)
    add("MoE gate/up, 32-row GROUPS (fused-GQ layout, a WG owns 4 consecutive tiles)", n, f"U={U} x 16 groups; one group = 4 tile-times", U * 16, NWG, 4 * math.ceil(U * 16 / NWG), 4 * U * 16 / NWG)
    # down: tile = 8 rows (ll=4, RS=2, RPW 4); waves of a WG take experts u = w, w+8, ...
    rounds_dn = math.ceil(U / 8)
    add(f"MoE down: 256 tiles of 8 rows x U experts (wave w takes experts w, w+8, ..; ceil(U/8) = {rounds_dn} expert rounds per tile)", n, f"U={U}; tile-rounds {math.ceil(256 / NWG)}; wave efficiency U/(8*{rounds_dn}) = {U / (8 * rounds_dn):.2f}", 256, NWG,
        math.ceil(256 / NWG), 256 / NWG)
for n in (1, 2, 3, 4):
    add("QSA attention (one job = one head of one token)", n, f"16 heads x {n} tokens", 16 * n, NWG, math.ceil(16 * n / NWG), 16 * n / NWG)
add("GDN step (one V head per WG)", "1-4", "32 V heads", 32, NWG, 1, 32 / NWG)
add("MoE router top-8 + shared gate scalar (T, WGs 0..2N-1)", "1-4", "N + N WGs", 2, NWG, 1, 0)
add("A0 prepare (one (token, stream) per WG)", "1-4", "4 x N units", 4, NWG, 1, 4 / NWG)
add("GQ quantise hidden (one 32-block per wave)", "1-4", "(U*N + N) * 16 blocks / 8 waves", 0, NWG, 0, 0)

print("\n".join(lines))
print()
print("| phase | N | structure | units | WGs | busy | ideal rounds | rounds | |")
print("|---|---:|---|---:|---:|---:|---:|---:|---|")
print("\n".join(extra))
