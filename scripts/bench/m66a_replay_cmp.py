#!/usr/bin/env python3
"""M6.6a: per-turn comparison of two agent-replay sessions (agent_replay.py jsonl) with the same seed: new prompt tokens, prefill chunks, server prefill ms, TTFT.
Usage: m66a_replay_cmp.py A.jsonl B.jsonl. Turns whose prompt or reused counts differ between A and B are marked (then the conversations diverged)."""
import json, sys, statistics as S
def load(p): return [json.loads(l) for l in open(p)]
A, B = load(sys.argv[1]), load(sys.argv[2])
print(f"A = {sys.argv[1]}\nB = {sys.argv[2]}")
print("| turn | prompt | new tokens | chunks | prefill A ms | prefill B ms | B - A | TTFT A s | TTFT B s | same prompt |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
dp, dt, same_all = [], [], True
for a, b in zip(A, B):
    sa, sb = a.get("server", {}), b.get("server", {})
    new = sa.get("prompt", 0) - sa.get("reused", 0)
    same = sa.get("prompt") == sb.get("prompt") and sa.get("reused") == sb.get("reused")
    same_all &= same
    pa, pb = sa.get("prefill_ms", float("nan")), sb.get("prefill_ms", float("nan"))
    ch = a.get("timing", {}).get("pf_chunks", "")
    print(f"| {a['turn']} | {sa.get('prompt')} | {new} | {ch:.0f} | {pa} | {pb} | {pb - pa} | {a['ttft_s']:.3f} | {b['ttft_s']:.3f} | {'yes' if same else 'NO'} |")
    if a["turn"] > 0 and same: dp.append(pb - pa); dt.append(b["ttft_s"] - a["ttft_s"])
if dp:
    print(f"\nturns 1.. with the same prompt: {len(dp)}; prefill B - A: mean {S.mean(dp):.1f} ms, median {S.median(dp):.1f} ms; TTFT B - A: mean {S.mean(dt) * 1000:.1f} ms, median {S.median(dt) * 1000:.1f} ms")
    print(f"sum prefill A {sum(x['server']['prefill_ms'] for x in A[1:len(B)]):.0f} ms, B {sum(x['server']['prefill_ms'] for x in B[1:len(A)]):.0f} ms (turns 1..); sum TTFT A {sum(x['ttft_s'] for x in A[1:len(B)]):.2f} s, B {sum(x['ttft_s'] for x in B[1:len(A)]):.2f} s")
print("all prompts identical" if same_all else "prompts DIVERGED in some turns")
