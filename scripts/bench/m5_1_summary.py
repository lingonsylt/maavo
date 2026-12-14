#!/usr/bin/env python3
"""M5.1 summary: markdown tables from bench/results/m5.1/<tag>/*.json (maavo-ref --mtp-study reports).
usage: m5_1_summary.py <tag> [suffix] [inspect.txt]
suffix selects the ranking variant of the report names (e.g. _rgen); inspect.txt is `maavo-inspect <gguf>` output of the
same model, used for the MTP block bytes per draft step (blk.40 tensors; experts counted 8 of 256).
"""
import json, sys, glob, os, math, re
tag = sys.argv[1]
suf = sys.argv[2] if len(sys.argv) > 2 else ""
insp = sys.argv[3] if len(sys.argv) > 3 else None
d = os.path.join("bench/results/m5.1", tag)

def load(pattern_prefix):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, pattern_prefix + "*" + suf + ".json"))):
        b = os.path.basename(p)[:-5]
        if suf: b = b[:-len(suf)]
        if b.startswith("ablate_"): continue
        if not suf and re.search(r"_r[a-z]+$", b): continue
        out[b] = json.load(open(p))
    return out

gen = load("gen_"); tf = load("tf_")
groups = {"chat (gen)": [k for k in gen if k.startswith("gen_chat")],
          "code (gen)": [k for k in gen if k.startswith("gen_code")],
          "math (gen)": [k for k in gen if k.startswith("gen_math")],
          "multilingual de/zh/sv chat (gen)": [k for k in gen if k.startswith("gen_ml")]}
for k in tf: groups[k.replace("tf_", "corpus ") + " (tf)"] = [k]
allr = {**gen, **tf}

def merge(keys):
    r0 = allr[keys[0]]
    K = r0["k_max"]
    heads = []
    for i, h in enumerate(r0["heads"]):
        hist = [sum(allr[k]["heads"][i]["hist_accepted_leading"][L] for k in keys) for L in range(K + 1)]
        hc = [sum(allr[k]["heads"][i]["hist_leading_equal_to_corpus_token"][L] for k in keys) for L in range(K + 1)]
        heads.append({"V": h["V"], "bytes": h["head_bytes_per_draft_step"], "hist": hist, "hc": hc,
                      "cut": sum(allr[k]["heads"][i]["chains_cut_by_corpus_divergence"] for k in keys)})
    return K, sum(allr[k]["positions"] for k in keys), heads

def stats(hist, k):
    n = sum(hist)
    mean = sum(min(L, k) * c for L, c in enumerate(hist)) / n
    var = sum((min(L, k) - mean) ** 2 * c for L, c in enumerate(hist)) / n
    return n, mean, math.sqrt(var / n)

# MTP block bytes per draft step from the inspect listing
nonhead = None
if insp:
    dense = exps = 0
    for line in open(insp):
        m = re.match(r"\s*blk\.40\.(\S+)\s+(\S+)\s+\[[^\]]*\]\s+(\d+)\s", line)
        if m:
            if "_exps" in m.group(1): exps += int(m.group(3))
            else: dense += int(m.group(3))
    nonhead = (dense, exps * 8 // 256)
    print(f"MTP block per draft step excluding the output head: dense {dense:,} B + 8 routed experts {exps*8//256:,} B = {dense + exps*8//256:,} B\n")

for g, keys in groups.items():
    keys = [k for k in keys if k in allr]
    if not keys: continue
    K, n, heads = merge(keys)
    print(f"### {g}: {n} drafted positions ({', '.join(keys)})\n")
    print("| head V | head bytes/step | " + " | ".join(f"E[acc+1] k={k}" for k in range(1, K + 1)) + " | P(L>=1) | P(L>=2) | P(L>=3) | P(L>=4) | draft_1 = full |")
    print("|---|---|" + "---|" * (K + 5))
    for i, h in enumerate(heads):
        row = [("full 248320" if h["V"] >= 248320 else str(h["V"])), f"{h['bytes']/1e6:.1f} MB"]
        for k in range(1, K + 1):
            nn, m, se = stats(h["hist"], k)
            row.append(f"{1+m:.3f} ±{se:.3f}")
        for j in range(1, K + 1):
            row.append(f"{sum(h['hist'][j:])/n*100:.1f}%")
        eq = allr[keys[0]]["heads"][i]["draft_j_equals_full_head_draft_j"][0] if len(keys) == 1 else sum(allr[k]["heads"][i]["draft_j_equals_full_head_draft_j"][0] for k in keys)
        row.append(f"{eq/n*100:.1f}%")
        print("| " + " | ".join(row) + " |")
    full = heads[-1]
    print("\nAcceptance distribution of the full head, P(accepted = a) for a = 0..k (counts L=0..K: " + ", ".join(map(str, full["hist"])) + "):\n")
    print("| k | " + " | ".join(f"a={a}" for a in range(K + 1)) + " | mean accepted | E[acc+1] |")
    print("|---|" + "---|" * (K + 3))
    for k in range(1, K + 1):
        ps = [full["hist"][a] / n for a in range(k)] + [sum(full["hist"][k:]) / n]
        ps += [None] * (K - k)
        nn, m, se = stats(full["hist"], k)
        print(f"| {k} | " + " | ".join("" if p is None else f"{p*100:.1f}%" for p in ps) + f" | {m:.3f} | {1+m:.3f} |")
    if nonhead:
        step_nh = nonhead[0] + nonhead[1]
        print(f"\nDraft-side bytes read per emitted token = k x (head V bytes + {step_nh/1e6:.1f} MB MTP block) / E[acc+1] (MB; trunk verify bytes not included):\n")
        print("| head V | bytes/draft step | " + " | ".join(f"k={k}" for k in range(1, K + 1)) + " |")
        print("|---|---|" + "---|" * K)
        for h in heads:
            st = h["bytes"] + step_nh
            row = [("full" if h["V"] >= 248320 else str(h["V"])), f"{st/1e6:.1f} MB"]
            for k in range(1, K + 1):
                nn, m, se = stats(h["hist"], k)
                row.append(f"{k*st/(1+m)/1e6:.1f}")
            print("| " + " | ".join(row) + " |")
    if g.endswith("(tf)"):
        print(f"\nChains cut because the corpus left the trunk's greedy path (lower bound): full head {full['cut']} of {n} positions.")
    print()
