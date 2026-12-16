#!/usr/bin/env python3
"""M6.4 prefill ceiling: per-phase work (FLOPs, bytes) from the UD-IQ4_XS tensor shapes and the measured phase times of a maavo-run
--prefill-prof log (scripts/bench/m64_run.sh). Usage:
    m64_ceiling.py LOG LEN [--prefix P] [--clock MHZ] [--bw GBPS] [--ab A|B]
--ab A|B: take the phase table of the last run of that variant of a paired A/B log (--prefill-ab ... --prefill-prof).
LEN: prompt tokens of the phase table to use; --prefix P: the tokens are evaluated at positions P .. P + LEN - 1 (incremental prefill).
Peaks: WMMA F16 512 FLOP/clk/CU x 60 CUs; FP32 VALU 2 x 2 x 32 x 2 = 256 FLOP/clk/CU without dual issue (x2 with VOPD dual issue);
DRAM 616 GB/s (M0.2 measured read). The floor of a phase is max(FLOP / peak, bytes / bandwidth) for the units its kernels use.
Every number printed is computed from the shapes below; nothing is measured here except the phase times read from the log."""
import re
import sys

E, HC, HD = 2048, 4, 8192
L_GDN, L_QSA, L_ALL = 30, 10, 40


def parse_ab(log, want_len, which):
    """Phase table of the last run of variant `which` (A or B) of a paired A/B log (maavo-run --prefill-ab ... --prefill-prof)."""
    phases, cur, take = {}, None, False
    for line in open(log):
        m = re.match(r"^phases of the last (A|B) run", line)
        if m:
            take = m.group(1) == which
            continue
        if line.startswith("prefill:"):
            cur = {} if take else None
            take = False
            continue
        m = re.match(r"^\s{2}(\S.*?)\s+([\d.]+) ms\s+[\d.]+%$", line)
        if m and cur is not None:
            cur[m.group(1).strip()] = float(m.group(2))
            continue
        if cur and not m:
            phases = dict(cur)
            cur = None
        m = re.match(r"^\s*(\d+) tokens.*\[" + which + r"\]: median ([\d.]+) ms", line)
        if m and int(m.group(1)) == want_len and phases:
            phases["__median_ms"] = float(m.group(2))
            return phases
    return phases if "__median_ms" in phases else {}


def parse(log, want_len):
    phases, cur = {}, None
    for line in open(log):
        if line.startswith("prefill:"):
            cur = {}
            continue
        m = re.match(r"^\s{2}(\S.*?)\s+([\d.]+) ms\s+[\d.]+%$", line)
        if m and cur is not None:
            cur[m.group(1).strip()] = float(m.group(2))
            continue
        m = re.match(r"^\s*(\d+) tokens.*median ([\d.]+) ms", line)
        if m and cur:
            if int(m.group(1)) == want_len:
                phases = dict(cur)
                phases["__median_ms"] = float(m.group(2))
            cur = None
    return phases


def work(L, P):
    """Total FLOPs and minimum DRAM bytes per phase group for tokens at positions P .. P + L - 1."""
    toks = range(P, P + L)
    cells = sum(min(p + 1, 2051) for p in toks)                  # attended cells (512 blocks of 4 + tail, or all before 2048)
    blocks = sum((p + 1) // 4 for p in toks if (P + L) // 4 > 512)   # indexer score columns (the kernel runs once the context passes 512 blocks)
    mm = lambda n_in, n_out: 2.0 * n_in * n_out                   # FLOP per token of a dense GEMM
    w = {}
    # WMMA groups: FLOPs; bytes: activations in + out (F16 in, F32 out) per token, weights once per 4096-token chunk
    chunks = (L + 4095) // 4096
    # combine_norm per token: H read + write (F32 x 8192), y read (F32 x 2048), xn16 write (F16 x 8192). The attention-side one runs inside the "hc down gemm" tick.
    cn = 32768 * 2 + 8192 + 16384
    # hc op per token: xn16 read (A of the down GEMM), H read by the mix, a32 + a16 written; the z / lo / gate intermediates are not part of the floor
    w["hc ops x80 (+ attn-side combine_norm x40)"] = dict(flop=80 * L * (mm(HD, 260) + mm(256, HD)), byt=80 * L * (16384 + 32768 + 8192 + 4096) + 80 * chunks * 4.0e6 + 40 * L * cn,
                                                          unit="wmma")
    w["combine (+norm, after the MoE) x40"] = dict(flop=0, byt=40 * L * cn, unit="bw")
    w["gdn gemm in"] = dict(flop=L_GDN * L * (mm(E, 12288) + mm(E, 64)), byt=L_GDN * (L * (4096 + 49152 + 256) + chunks * 17.4e6), unit="wmma")
    w["gdn conv+norm"] = dict(flop=0, byt=L_GDN * L * (32768 + 32768), unit="bw")
    w["gdn scan (VALU, sequential form)"] = dict(flop=L_GDN * L * 32 * 3 * 128 * 128 * 2.0, byt=L_GDN * L * (32768 + 16384), unit="valu")
    w["gdn gemm out"] = dict(flop=L_GDN * L * mm(4096, E), byt=L_GDN * (L * (16384 + 8192 + 8192) + chunks * 8.9e6), unit="wmma")
    w["qsa gemm in"] = dict(flop=L_QSA * L * (mm(E, 8192) + 2 * mm(E, 512) + mm(E, 128) + mm(E, 512)), byt=L_QSA * L * (4096 + 4096 + 4 * (8192 + 1024 + 128 + 512)), unit="wmma")
    w["qsa score (WMMA)"] = dict(flop=L_QSA * blocks * 4 * 128 * 2.0, byt=L_QSA * blocks * 4.0, unit="wmma")
    w["qsa topk"] = dict(flop=0, byt=L_QSA * blocks * 4.0 * 2, unit="bw")
    w["qsa attn"] = dict(flop=L_QSA * cells * 16 * 256 * 2 * 2.0, byt=L_QSA * L * (16384 + 8192), unit="wmma")
    w["qsa gemm out"] = dict(flop=L_QSA * L * mm(4096, E), byt=L_QSA * L * (8192 + 8192), unit="wmma")
    w["moe router (F32 VALU)"] = dict(flop=L_ALL * L * mm(E, 256), byt=L_ALL * L * (8192 + 1024), unit="valu")
    w["moe gate/up"] = dict(flop=L_ALL * L * 8 * 2 * mm(E, 512), byt=L_ALL * chunks * 256 * 2 * 557056 + L_ALL * L * 8 * (4096 + 1024), unit="wmma")
    w["moe down (+combine)"] = dict(flop=L_ALL * L * 8 * mm(512, E), byt=L_ALL * chunks * 256 * 589824 + L_ALL * L * 8 * (1024 + 4096), unit="wmma")
    w["moe shared"] = dict(flop=L_ALL * L * 3 * mm(E, 512), byt=L_ALL * L * (4096 + 3 * 2048 + 8192), unit="wmma")
    w["ple"] = dict(flop=L * (mm(E, 8192) + mm(E, E)), byt=L * (16 * 72 + 32768 * 3), unit="wmma")
    return w


GROUPS = {
    "hc ops x80 (+ attn-side combine_norm x40)": ["hc norm", "hc down gemm", "hc up gemm", "hc mix out", "hc fused", "hc up+mix"],
    "combine (+norm, after the MoE) x40": ["combine"],
    "gdn gemm in": ["gdn gemm in"],
    "gdn conv+norm": ["gdn conv+norm"],
    "gdn scan (VALU, sequential form)": ["gdn scan"],
    "gdn gemm out": ["gdn gemm out"],
    "qsa gemm in": ["qsa gemm in", "qsa prep+pool"],
    "qsa score (WMMA)": ["qsa score"],
    "qsa topk": ["qsa topk"],
    "qsa attn": ["qsa attn"],
    "qsa gemm out": ["qsa gemm out"],
    "moe router (F32 VALU)": ["moe router gemm", "moe route", "moe route+sort"],
    "moe gate/up": ["moe gate/up"],
    "moe down (+combine)": ["moe down", "moe combine"],
    "moe shared": ["moe shared gemms"],
    "ple": ["ple"],
}


def main():
    a = sys.argv[1:]
    log, L = a[0], int(a[1])
    P = int(a[a.index("--prefix") + 1]) if "--prefix" in a else 0
    clk = float(a[a.index("--clock") + 1]) if "--clock" in a else 2124.0
    bw = float(a[a.index("--bw") + 1]) if "--bw" in a else 616.0
    ph = parse_ab(log, L, a[a.index("--ab") + 1]) if "--ab" in a else parse(log, L)
    if not ph:
        sys.exit(f"no phase table for {L} tokens in {log}")
    wmma = 512 * 60 * clk * 1e6
    valu = 256 * 60 * clk * 1e6
    w = work(L, P)
    print(f"# {log}: {L} tokens at positions {P}..{P + L - 1}; clock {clk:.0f} MHz: WMMA F16 peak {wmma / 1e12:.1f} TFLOP/s, FP32 VALU {valu / 1e12:.1f} TFLOP/s "
          f"(x2 with dual issue), DRAM {bw:.0f} GB/s")
    print("| phase group | measured ms | FLOP (T) | DRAM bytes (GB) | floor ms | floor bound | efficiency | achieved |")
    print("|---|---|---|---|---|---|---|---|")
    used, tm, tf = set(), 0.0, 0.0
    for g, names in GROUPS.items():
        ms = sum(ph.get(n, 0.0) for n in names)
        used.update(names)
        x = w[g]
        t_c = x["flop"] / (wmma if x["unit"] == "wmma" else valu) * 1e3 if x["flop"] else 0.0
        t_b = x["byt"] / (bw * 1e9) * 1e3
        fl = max(t_c, t_b)
        bound = ("WMMA" if x["unit"] == "wmma" else "VALU") if t_c >= t_b else "DRAM"
        ach = f"{x['flop'] / (ms * 1e-3) / 1e12:.1f} TFLOP/s" if x["flop"] and ms else (f"{x['byt'] / (ms * 1e-3) / 1e9:.0f} GB/s" if ms else "-")
        print(f"| {g} | {ms:.1f} | {x['flop'] / 1e12:.2f} | {x['byt'] / 1e9:.1f} | {fl:.1f} | {bound} | {100 * fl / ms if ms else 0:.0f}% | {ach} |")
        tm += ms
        tf += fl
    rest = sum(v for k, v in ph.items() if k not in used and not k.startswith("__"))
    print(f"| other (start, end, head, mtp) | {rest:.1f} | | | | | | |")
    print(f"| **sum of phases** | {tm + rest:.1f} | | | {tf:.1f} | | {100 * tf / (tm + rest):.0f}% | |")
    print(f"host wall median {ph['__median_ms']:.1f} ms = {L / ph['__median_ms'] * 1e3:.1f} tok/s; floor sum {tf:.1f} ms = {L / tf * 1e3:.0f} tok/s")


if __name__ == "__main__":
    main()
