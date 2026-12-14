#!/usr/bin/env python3
"""M2.4: old (M3.1 kernels, pristine build) vs terms=1 (new code, single-term) vs terms=2 (two-term) kernel timings.
usage: python3 -I scripts/bench/m2_4_summary.py bench/results/m2.4   (reads old_{a,b}, terms1_{a,b}, terms2_{a,b})
Each value is the mean of the two rounds a and b (the rounds agree to better than 1% in this session)."""
import json, sys
root = sys.argv[1]
COUNT = {"attn_qkv_gate":30,"ssm_out":30,"ssm_beta_alpha":30,"attn_q":10,"attn_k":10,"attn_v":10,"attn_output":10,
 "shexp_gate":40,"shexp_up":40,"shexp_down":40,"hc_attn_down_inject":40,"hc_ffn_down_inject":40,"hc_attn_up":40,
 "hc_ffn_up":40,"output_hc_down":1,"output_hc_up":1,"output (head)":1}
def load(d):
    g = json.load(open(f"{root}/{d}/gemv_results.json")); m = json.load(open(f"{root}/{d}/moe_results.json"))
    return ({(r["label"], r["n"]): r["us_batched"] for r in g["results"]},
            {(r["mode"], r["n"]): r["us_batched"] for r in m["results"] if r["kind"] == "iq4xs_q4k"})
V = {}
for k in ("old", "terms1", "terms2"):
    a, b = load(k + "_a"), load(k + "_b")
    V[k] = ({x: (a[0][x] + b[0][x]) / 2 for x in a[0]}, {x: (a[1][x] + b[1][x]) / 2 for x in a[1]})
labels = [l for (l, n) in V["old"][0] if n == 1 and l != "quantize_x"]
print("## Dense GEMV, us per call (batched, cold weights), old / single-term flag / two-term\n")
print("| tensor | N=1 old | N=1 1-term | N=1 2-term | 2-term vs old | N=2 old / 2-term | N=4 old / 2-term | N=8 old / 2-term |")
print("|---|---|---|---|---|---|---|---|")
for l in labels + ["quantize_x"]:
    r = []
    for n in (1, 2, 4, 8):
        r.append(tuple(V[k][0].get((l, n)) for k in ("old", "terms1", "terms2")))
    if r[0][0] is None: continue
    print(f"| {l} | {r[0][0]:.2f} | {r[0][1]:.2f} | {r[0][2]:.2f} | {100*(r[0][2]/r[0][0]-1):+.1f}% | " + " | ".join((f"{x[0]:.2f} / {x[2]:.2f}" if x[0] is not None else "-") for x in r[1:]) + " |")
print("\n## MoE layer (gate+up+SwiGLU, down, combine; random expert sets), us per layer\n")
print("| N | old | 1-term | 2-term | 2-term vs old |")
print("|---|---|---|---|---|")
for n in (1, 2, 4, 8):
    o, t1, t2 = (V[k][1][("random", n)] for k in ("old", "terms1", "terms2"))
    print(f"| {n} | {o:.2f} | {t1:.2f} | {t2:.2f} | {100*(t2/o-1):+.1f}% |")
print("\n## Kernel time per token (sum of GEMVs as in M3.1 per_token_estimate; ms, batched)\n")
print("| N | old | 1-term | 2-term | 2-term vs old |")
print("|---|---|---|---|---|")
ROOF = 616.0; DENSE_TOTAL = 2.113e9
for n in (1, 2, 4, 8):
    tot = []
    for k in ("old", "terms1", "terms2"):
        g, m = V[k]
        dense = sum(COUNT[l] * g[(l, n)] for l in COUNT)
        cb = 0  # covered bytes are identical for every variant; uncovered est. is the same constant as M3.1 (258 us)
        tot.append((dense + 258 + 40 * m[("random", n)]) / 1000)
    print(f"| {n} | {tot[0]:.3f} | {tot[1]:.3f} | {tot[2]:.3f} | {100*(tot[2]/tot[0]-1):+.1f}% |")
