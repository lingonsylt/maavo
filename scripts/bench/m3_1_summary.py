#!/usr/bin/env python3
"""M3.1: per-token decode estimate from gemv_results.json (+ optional moe_results.json).
usage: python3 -I scripts/bench/m3_1_summary.py bench/results/m3.1/gemv_results.json [moe_results.json]
Counts are calls per decoded token (UD-IQ4_XS trunk, 40 layers: 30 GDN + 10 attention)."""
import json, sys
COUNT = {"attn_qkv_gate":30,"ssm_out":30,"ssm_beta_alpha":30,"attn_q":10,"attn_k":10,"attn_v":10,"attn_output":10,
 "shexp_gate":40,"shexp_up":40,"shexp_down":40,"hc_attn_down_inject":40,"hc_ffn_down_inject":40,"hc_attn_up":40,
 "hc_ffn_up":40,"output_hc_down":1,"output_hc_up":1,"output (head)":1}
ROOF=616.0; DENSE_TOTAL=2.113e9; ALL_AT_ROOF_MS=4.4
g=json.load(open(sys.argv[1])); moe=json.load(open(sys.argv[2])) if len(sys.argv)>2 else None
print("| N | dense covered: sum us (batched) | dense covered: sum us (single launch) | covered bytes | uncovered dense bytes at roofline (est.) | experts us (8x40) | total ms (batched) | total ms (single) | vs 4.4 ms |")
print("|---|---|---|---|---|---|---|---|---|")
for n in (1,2,4,8):
    rows=[r for r in g["results"] if r["n"]==n and r["label"] in COUNT]
    sb=sum(COUNT[r["label"]]*r["us_batched"] for r in rows); ss=sum(COUNT[r["label"]]*r["us_single"] for r in rows)
    cb=sum(COUNT[r["label"]]*r["bytes"] for r in rows); unc=max(0,DENSE_TOTAL-cb); uus=unc/(ROOF*1e3)
    eb=es=0.0
    if moe:
        m=[r for r in moe["results"] if r["n"]==n and r["kind"]=="iq4xs_q4k" and r["mode"]=="random"]
        if m: eb=40*m[0]["us_batched"]; es=40*m[0]["us_single"]
    tb=(sb+uus+eb)/1000; ts=(ss+uus+es)/1000
    print(f"| {n} | {sb:.0f} | {ss:.0f} | {cb/1e6:.0f} MB | {unc/1e6:.0f} MB = {uus:.0f} us | {eb:.0f} | {tb:.2f} | {ts:.2f} | {tb/ALL_AT_ROOF_MS:.2f}x / {ts/ALL_AT_ROOF_MS:.2f}x |")
