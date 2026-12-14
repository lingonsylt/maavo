#!/usr/bin/env python3
"""M3.8: assemble the attribution table from bench/results/m3.8/attrib/{pb_full,pb_loads,pb_cres,pb_solo}_N*.txt and mono_N*.txt and evaluate the decision
rules of bench/spikes/m3.8/DECISION_RULES.md. usage: m3_8_table.py [dir]"""
import re, sys, os, collections

D = sys.argv[1] if len(sys.argv) > 1 else "bench/results/m3.8/attrib"
NAMES = {0: "qkvz+beta (GDN G1)", 1: "ssm_out (G3)", 2: "qsa q/k/v/idx (Q1)", 3: "qsa o (Q6)", 4: "hc down (A1)", 5: "hc up+mix+quant (A2)", 6: "router (R)",
         7: "shared gate/up (T)", 8: "MoE gate/up (GU)", 9: "MoE quantize hidden (GQ)", 10: "MoE down+shared down (DN)", 11: "GU grouped order (probe)", 12: "A0 prepare"}
MONO = {0: ["gdn: qkvz/beta gemv+conv"], 1: ["gdn: ssm_out gemv"], 2: ["qsa: q/k/v/idx gemv"], 3: ["qsa: o gemv"], 4: ["hc attn: down", "hc ffn: down"],
        5: ["hc attn: up+mix+quant", "hc ffn: up+mix+quant"], 6: ["moe: router"], 7: ["moe: top-8 + shared gate/up"], 8: ["moe: gate/up+swiglu"],
        9: ["moe: quantize hidden"], 10: ["moe: down+combine (+shared down)"], 12: ["hc attn: prep streams", "hc ffn: prep streams"]}
UN = {1: 8, 2: 13, 3: 17, 4: 20}
GUB = 540672          # bytes of gate + up of one IQ2_XXS expert (2 x 270336)
DNB = 303104          # bytes of the down matrix of one IQ2_XS expert (77594624 / 256)

def read_pb(fn):
    """-> {(mode, hot, flush): median us}"""
    r = {}
    if not os.path.exists(fn):
        return r
    for line in open(fn):
        m = re.search(r"mode=(\d+) N=(\d+) reps=\d+ hot=(\d+) U=(\d+) flush_mb=(\d+): .*median ([0-9.]+)", line)
        if m:
            r[(int(m.group(1)), int(m.group(3)), int(m.group(5)))] = float(m.group(6))
    return r

def read_mono(fn):
    """-> {phase name: us/each} from the 'window N=.. phase profile' table (the first table of the file is the sequential N=1 decode profile and is skipped)"""
    r = {}
    if not os.path.exists(fn):
        return r
    on = False
    for line in open(fn):
        if re.match(r"window N=\d+ phase profile", line):
            on = True
            continue
        if not on:
            continue
        if line.strip().startswith("total"):
            break
        m = re.match(r"\s{2}(\S.*?)\s{2,}([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$", line)
        if m and not line.strip().startswith("phase"):
            r[m.group(1).strip()] = float(m.group(4))
    return r

pb = {v: {n: read_pb(f"{D}/pb_{v}_N{n}.txt") for n in (1, 2, 3, 4)} for v in ("full", "loads", "cres", "solo")}
mono = {n: read_mono(f"{D}/mono_N{n}.txt") for n in (1, 2, 3, 4)}

def mono_of(mode, n):
    xs = [mono[n][k] for k in MONO.get(mode, []) if k in mono[n]]
    return sum(xs) / len(xs) if xs else None

def g(v, n, mode, hot, flush):
    return pb[v][n].get((mode, hot, flush))

def f(x, w=7):
    return f"{x:{w}.2f}" if x is not None else " " * (w - 1) + "-"

out = []
out.append("# Attribution table (us per phase instance, median of per-repetition times; barrier included)\n")
out.append("mono = real kernel `--prof` (us/each); full = phase_bench with every phase compiled in (one kernel, like the monolith); solo = phase_bench with only that phase compiled in")
out.append("(own register budget); cold = rotating layers / expert windows, flush = cold + 256 MiB cache flush before every repetition, hot = same layer every repetition;")
out.append("loads = cold, arithmetic removed; cres = cold, weight rows aliased to 8 rows (cache-resident loads, arithmetic unchanged).\n")
for mode in sorted(NAMES):
    out.append(f"## {NAMES[mode]}\n")
    out.append("| N | U | mono | full cold | full flush | full hot | solo cold | solo flush | solo hot | loads | cres | mono-solo flush | hot/flush (solo) | loads/cold | cres/cold |")
    out.append("|--:|--:|-----:|----------:|-----------:|---------:|----------:|-----------:|---------:|------:|-----:|----------------:|-----------------:|-----------:|----------:|")
    for n in (1, 2, 3, 4):
        mo = mono_of(mode, n)
        fc, ff, fh = g("full", n, mode, 0, 0), g("full", n, mode, 0, 256), g("full", n, mode, 1, 0)
        sc, sf, sh = g("solo", n, mode, 0, 0), g("solo", n, mode, 0, 256), g("solo", n, mode, 1, 0)
        lo, cr = g("loads", n, mode, 0, 0), g("cres", n, mode, 0, 0)
        u = UN[n] if 8 <= mode <= 11 else ""
        d1 = f(mo - sf) if mo is not None and sf is not None else "-"
        hf = f"{sh / sf:.2f}" if sh and sf else "-"
        lr = f"{lo / fc:.2f}" if lo and fc else "-"
        cr_ = f"{cr / fc:.2f}" if cr and fc else "-"
        out.append(f"| {n} | {u} | {f(mo)} | {f(fc)} | {f(ff)} | {f(fh)} | {f(sc)} | {f(sf)} | {f(sh)} | {f(lo)} | {f(cr)} | {d1} | {hf} | {lr} | {cr_} |")
    out.append("")

# ---- decision rules
out.append("# Decision rules (bench/spikes/m3.8/DECISION_RULES.md)\n")
out.append("## D1: monolith effect on the dense phase classes (iso = solo flush, cold reference without monolith effects; iso2 = full flush)\n")
out.append("| class | iso(1) | iso(2) | iso(2)/iso(1) | iso2(2)/iso2(1) | mono(1) | mono(2) | mono(2)/mono(1) | verdict |")
out.append("|---|--:|--:|--:|--:|--:|--:|--:|---|")
for mode in (0, 1, 2, 3, 4, 5, 6, 7):
    i1, i2 = g("solo", 1, mode, 0, 256), g("solo", 2, mode, 0, 256)
    j1, j2 = g("full", 1, mode, 0, 256), g("full", 2, mode, 0, 256)
    m1, m2 = mono_of(mode, 1), mono_of(mode, 2)
    if None in (i1, i2, m1, m2):
        out.append(f"| {NAMES[mode]} | unavailable (missing data) | | | | | | | |")
        continue
    ri, rm = i2 / i1, m2 / m1
    rj = j2 / j1 if j1 and j2 else float("nan")
    if ri <= 1.05 and rm > 1.15: v = "monolith effect: option 7 justified for this class"
    elif ri > 1.05: v = "growth is in the tile code (isolated also grows > 5%): not a monolith effect"
    else: v = "mono growth <= 15%: nothing to explain"
    out.append(f"| {NAMES[mode]} | {i1:.2f} | {i2:.2f} | {ri:.3f} | {rj:.3f} | {m1:.2f} | {m2:.2f} | {rm:.3f} | {v} |")
out.append("")
out.append("## D2: cold ramp (hot(2) <= 0.85 x cold(2), solo kernel, flush as the cold reference)\n")
out.append("| phase | hot(2) | flush(2) | hot/flush | hot(1)/flush(1) | hot(4)/flush(4) | verdict |")
out.append("|---|--:|--:|--:|--:|--:|---|")
for mode in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
    h2, c2 = g("solo", 2, mode, 1, 0), g("solo", 2, mode, 0, 256)
    h1, c1 = g("solo", 1, mode, 1, 0), g("solo", 1, mode, 0, 256)
    h4, c4 = g("solo", 4, mode, 1, 0), g("solo", 4, mode, 0, 256)
    if None in (h2, c2):
        out.append(f"| {NAMES[mode]} | unavailable | | | | | |")
        continue
    r = h2 / c2
    v = "cold ramp >= 15%: option 9 trial justified" if r <= 0.85 else "option 9 dropped for this class"
    out.append(f"| {NAMES[mode]} | {h2:.2f} | {c2:.2f} | {r:.3f} | {(h1 / c1 if h1 and c1 else float('nan')):.3f} | {(h4 / c4 if h4 and c4 else float('nan')):.3f} | {v} |")
out.append("")
out.append("## D3: MoE structure, effective rate of the loads-only phase (full kernel, cold rotation)\n")
out.append("| phase | N | U | loads-only us | bytes read (MB) | GB/s | full cold us | full-cold GB/s | verdict |")
out.append("|---|--:|--:|--:|--:|--:|--:|--:|---|")
for mode, per in ((8, GUB), (10, DNB)):
    for n in (1, 2, 3, 4):
        lo, fc = g("loads", n, mode, 0, 0), g("full", n, mode, 0, 0)
        if lo is None or fc is None:
            out.append(f"| {NAMES[mode]} | {n} | | unavailable | | | | | |")
            continue
        extra = 0 if mode == 8 else 1114112   # shared down matrix (Q8_0 2048 x 512) read by the same phase
        by = UN[n] * per + extra
        gbs = by / (lo * 1e3)
        v = (">= 450: structure streams near the bound" if gbs >= 450 else "< 450: structure loss, reported to M3.9") if n >= 2 else "(N=1 not part of the rule)"
        out.append(f"| {NAMES[mode]} | {n} | {UN[n]} | {lo:.2f} | {by / 1e6:.2f} | {gbs:.0f} | {fc:.2f} | {by / (fc * 1e3):.0f} | {v} |")
out.append("")
out.append("## D4: compute exposure (full kernel, cold rotation): loads/cold and cres/cold\n")
out.append("| phase | N | cold | loads | cres | loads/cold | cres/cold | reading |")
out.append("|---|--:|--:|--:|--:|--:|--:|---|")
for mode in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10):
    for n in (1, 2, 3, 4):
        fc, lo, cr = g("full", n, mode, 0, 0), g("loads", n, mode, 0, 0), g("cres", n, mode, 0, 0)
        if None in (fc, lo, cr):
            continue
        rd = []
        if cr / fc >= 0.8: rd.append("compute/latency bound")
        if lo / fc >= 0.8: rd.append("load bound")
        out.append(f"| {NAMES[mode]} | {n} | {fc:.2f} | {lo:.2f} | {cr:.2f} | {lo / fc:.2f} | {cr / fc:.2f} | {', '.join(rd) or 'neither >= 0.8'} |")
out.append("")
out.append("## D5: tile order of a fused-GQ gate/up (GU grouped, probe) against the GQ phase it would remove\n")
out.append("| N | U | GU ordinary (solo flush) | GU grouped (solo flush) | loss us | GQ phase in the real kernel (mono) | GQ isolated (solo flush) | saving if the whole GQ phase vanished | net (saving - loss - ~0.5 us/tile epilogue allowance not included) |")
out.append("|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
for n in (1, 2, 3, 4):
    a, b = g("solo", n, 8, 0, 256), g("solo", n, 11, 0, 256)
    gq, gqi = mono_of(9, n), g("solo", n, 9, 0, 256)
    if None in (a, b, gq):
        out.append(f"| {n} | {UN[n]} | unavailable | | | | | | |")
        continue
    out.append(f"| {n} | {UN[n]} | {a:.2f} | {b:.2f} | {b - a:.2f} | {gq:.2f} | {f(gqi).strip()} | {gq:.2f} | {gq - (b - a):.2f} |")
print("\n".join(out))
