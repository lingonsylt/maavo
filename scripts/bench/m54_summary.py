#!/usr/bin/env python3
"""M5.4 summary: old MTP (M4.1c T=0, M5.3 T=0.7) vs the updated MTP file. Tables of decode tok/s median and tokens/round per prompt and speculative config."""
import re, os, statistics as st
P = ["chat_1","chat_2","chat_3","code_1","code_2","code_3","math_1","math_2","math_3","ml_de","ml_sv","ml_zh"]
rx = re.compile(r"^\s*(?:spec )?(1|2|3|a)\s*: decode tok/s median ([\d.]+).*?tokens/round ([\d.]+)")
rp = re.compile(r"^plain\s*:.*?decode tok/s median ([\d.]+)")
def rd(path):
    out = {}
    if not os.path.exists(path): return out
    for l in open(path):
        m = rx.match(l)
        if m: out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        m = rp.match(l)
        if m: out["plain"] = (float(m.group(1)), 1.0)
    return out
sets = {"T=0": ("bench/results/m4.1/m41c_iq4xs/{}.txt", "bench/results/m4.1/m54_iq4xs/{}.txt", ["1","2","3","a"]),
        "T=0.7 top_p 0.95": ("bench/results/m5.3/iq4xs_cache/t07_{}.txt", "bench/results/m5.4/t07_{}.txt", ["2","3","a"])}
for name, (o, n, cfgs) in sets.items():
    print(f"\n### {name}: decode tok/s median (old MTP -> updated MTP, delta %) and tokens/round (old -> new)\n")
    print("| prompt | plain old | plain new | " + " | ".join(f"k={c} tok/s" for c in cfgs) + " | " + " | ".join(f"k={c} tok/round" for c in cfgs) + " |")
    print("|" + "---|" * (3 + 2 * len(cfgs)))
    dl = {c: [] for c in cfgs}; ol = {c: [] for c in cfgs}; nl = {c: [] for c in cfgs}
    for p in P:
        a, b = rd(o.format(p)), rd(n.format(p))
        row = [p, f"{a['plain'][0]:.2f}" if "plain" in a else "-", f"{b['plain'][0]:.2f}" if "plain" in b else "-"]
        t = []
        for c in cfgs:
            if c in a and c in b:
                d = 100 * (b[c][0] / a[c][0] - 1); dl[c].append(d); ol[c].append(a[c][0]); nl[c].append(b[c][0])
                row.append(f"{a[c][0]:.2f} -> {b[c][0]:.2f} ({d:+.1f})"); t.append(f"{a[c][1]:.3f} -> {b[c][1]:.3f}")
            else: row.append("-"); t.append("-")
        print("| " + " | ".join(row + t) + " |")
    print("\nmedian over prompts of tok/s: " + "; ".join(f"k={c}: {st.median(ol[c]):.2f} -> {st.median(nl[c]):.2f} ({100*(st.median(nl[c])/st.median(ol[c])-1):+.2f} %), mean per-prompt delta {st.mean(dl[c]):+.2f} %, min/max {min(dl[c]):+.1f}/{max(dl[c]):+.1f}" for c in cfgs if dl[c]))
