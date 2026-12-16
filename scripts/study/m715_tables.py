#!/usr/bin/env python3
"""M7.15: markdown tables for the report from analysis/headscreen.json, analysis/margin.json and router.json."""
import json, sys, os
d = sys.argv[1]
h = json.load(open(os.path.join(d, "analysis/headscreen.json")))
m = json.load(open(os.path.join(d, "analysis/margin.json")))
r = json.load(open(os.path.join(d, "router.json")))
f = lambda x: f"{x:.2f}"
print("### Candidates per position, all 7,536 evaluated positions (N=1) and 2,502 windows of 3 (N=3 union)\n")
print("| design | sketch B/row | greedy N=1 mean | p50 | p99 | max | greedy N=3 union mean | top-20 N=1 mean | p50 | p99 | top-20 N=3 union mean | violations | min margin |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for n, x in h["designs"].items():
    if n.startswith("bits"):
        b = int(n[4:]); sk = b * 256 + 160
    else:
        k = int(n.split("_")[-1]); sk = 2 * k + 4
    a1, a20 = x["groups"]["all"]["1"], x["groups"]["all"]["20"]
    print(f"| {n} | {sk} | {f(a1['mean'])} | {a1['p50']:.0f} | {a1['p99']:.1f} | {a1['max']:.0f} | {f(x['union3']['1']['mean'])} | {f(a20['mean'])} | {a20['p50']:.0f} | {a20['p99']:.1f} | {f(x['union3']['20']['mean'])} | {x['violations']} | {x['min_margin']:.4f} |")
print("\n### Logit structure (reference logits, 7,536 positions)\n")
for k in ("top1_logit", "logit_gap_top1_top2", "logit_gap_top1_top20"):
    s = h[k]; print(f"- {k}: mean {s['mean']:.4f}, p50 {s['p50']:.4f}, p90 {s['p90']:.4f}, p99 {s['p99']:.4f}, min {s['min']:.4f}, max {s['max']:.4f}")
print("\n### Rows within delta of the K-th logit (lower bound on the candidates of any screen with uniform radius delta/2)\n")
print("| delta | top-1: mean | p50 | p99 | max | top-20: mean | p50 | p99 | max |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for dl in m["within_top1"]:
    a, b = m["within_top1"][dl], m["within_top20"][dl]
    print(f"| {dl} | {a['mean']:.2f} | {a['p50']:.1f} | {a['p99']:.1f} | {a['max']:.0f} | {b['mean']:.2f} | {b['p50']:.1f} | {b['p99']:.1f} | {b['max']:.0f} |")
print("\n### Bound radius R per (row, position) (64 positions x every 8th chunk of 2,048 rows)\n")
print("| design | mean | p10 | p50 | p99 | max |")
print("|---|---:|---:|---:|---:|---:|")
for n, s in m["radius"].items():
    print(f"| {n} | {s['mean']:.3f} | {s['p10']:.3f} | {s['p50']:.3f} | {s['p99']:.3f} | {s['max']:.3f} |")
print("\n### Hidden-state subspace (held-out PCA basis V_x; W energy under V_w and V_x)\n")
print("| k | mean ||(I-P)x||/||x|| | max | W energy in V_w | W energy in V_x |")
print("|---:|---:|---:|---:|---:|")
for k, e in h["energy"].items():
    print(f"| {k} | {e['x_resid_rel_Vx_mean']:.4f} | {e['x_resid_rel_Vx_max']:.4f} | {e['W_energy_Vw']:.4f} | {e['W_energy_Vx']:.4f} |")
print(f"\n### Router (bf16 and int8 sketch, exact top-8 of 256), {r['records']} (position, layer) records\n")
print("| sketch | mean | p50 | p99 | max | min | violations |")
print("|---|---:|---:|---:|---:|---:|---:|")
for k in ("bf16", "int8"):
    s = r["cand_" + k]; print(f"| {k} | {s['mean']:.4f} | {s['p50']:.0f} | {s['p99']:.0f} | {s['max']:.0f} | {s['min']:.0f} | {r['viol_' + k]} |")
pl = r["per_layer_mean_bf16"]
print(f"\nbf16 per-layer mean candidates: min {min(pl):.4f} (layer {pl.index(min(pl))}), max {max(pl):.4f} (layer {pl.index(max(pl))}); 8th-9th exact router logit gap: mean {r['gap8_9']['mean']:.5f}, p50 {r['gap8_9']['p50']:.5f}, min {r['gap8_9']['min']:.3g}")
