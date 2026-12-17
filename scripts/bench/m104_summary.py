#!/usr/bin/env python3
"""M10.4 replay summary: aggregate throughput, per-agent TTFT and output equality of agent_replay.py runs.

usage: m104_summary.py BASE.jsonl [BASE2.jsonl ...] -- TEST.jsonl [TEST2.jsonl ...]
  Every file is one run (agent_replay.py --out). Per run:
    aggregate tok/s = sum of completion tokens / (last turn end - first send), wall clock of the client;
    per agent: mean and max TTFT over its turns, and TTFT per turn;
    a hash of every (agent, turn) reply (content, reasoning, tool-call names and arguments).
  Then: mean aggregate of each group, the ratio test / base, per agent and turn the TTFT ratio (test mean over base mean), and whether the replies
  of every run equal those of the first base run (greedy runs must be equal: the scheduler is exact).
Prints numbers as computed; nothing is rounded beyond the printed precision.
"""
import hashlib
import json
import statistics
import sys


def load(path):
    rows = [json.loads(line) for line in open(path) if line.strip()]
    return rows


def reply_hash(r):
    h = hashlib.sha256()
    h.update((r.get("content") or "").encode())
    h.update(b"\0")
    h.update((r.get("reasoning") or "").encode())
    for c in r.get("tool_calls") or []:
        h.update(b"\1" + (c.get("name") or "").encode() + b"\2" + (c.get("arguments") or "").encode())
    return h.hexdigest()[:16]


def run_stats(rows):
    t0 = min(r["t_send"] for r in rows)
    t1 = max(r["t_send"] + r["wall_s"] for r in rows)
    gen = sum((r.get("usage") or {}).get("completion_tokens", 0) or 0 for r in rows)
    agents = sorted({r["agent"] for r in rows})
    ttft = {a: [r["ttft_s"] for r in sorted(rows, key=lambda x: x["turn"]) if r["agent"] == a] for a in agents}
    hashes = {(r["agent"], r["turn"]): reply_hash(r) for r in rows}
    conc = {}
    for r in rows:
        tm = r.get("timing") or {}
        for k in ("conc_passes", "conc_mean_c", "conc_queue_ms", "conc_chunk_waits", "conc_pieces", "conc_prefill_wait_ms", "conc_solo_calls", "conc_yields"):
            if k in tm and isinstance(tm[k], (int, float)):
                conc.setdefault(k, []).append(tm[k])
    return {"span": t1 - t0, "gen": gen, "agg": gen / (t1 - t0) if t1 > t0 else 0.0, "ttft": ttft, "hashes": hashes, "conc": conc, "n": len(rows)}


def main():
    if "--" not in sys.argv:
        print(__doc__)
        return 2
    i = sys.argv.index("--")
    base, test = sys.argv[1:i], sys.argv[i + 1:]
    stats = {}
    for p in base + test:
        stats[p] = run_stats(load(p))
        s = stats[p]
        print(f"{p}: {s['n']} turns, {s['gen']} tokens generated in {s['span']:.3f} s: aggregate {s['agg']:.2f} tok/s")
        for a, v in s["ttft"].items():
            print(f"    agent {a}: TTFT mean {statistics.mean(v):.3f} s, max {max(v):.3f} s, per turn " + " ".join(f"{x:.3f}" for x in v))
        if s["conc"]:
            print("    scheduler per request (mean): " + ", ".join(f"{k} {statistics.mean(v):.2f}" for k, v in sorted(s["conc"].items())))
    ref = stats[base[0]]["hashes"]
    for p in base + test:
        h = stats[p]["hashes"]
        diff = sorted(k for k in set(ref) | set(h) if ref.get(k) != h.get(k))
        first = diff[0] if diff else None
        print(f"replies of {p} vs {base[0]}: {len(h) - len(diff) if len(h) >= len(diff) else 0} of {len(h)} equal" + (f", first difference at agent {first[0]} turn {first[1]}" if first else ""))
    ab = [stats[p]["agg"] for p in base]
    at = [stats[p]["agg"] for p in test]
    print(f"aggregate tok/s: base {' '.join(f'{x:.2f}' for x in ab)} (mean {statistics.mean(ab):.2f}); test {' '.join(f'{x:.2f}' for x in at)} (mean {statistics.mean(at):.2f}); "
          f"ratio of means {statistics.mean(at) / statistics.mean(ab):.4f}")
    agents = sorted(stats[base[0]]["ttft"])
    worst = 0.0
    for a in agents:
        bm = statistics.mean(statistics.mean(stats[p]["ttft"][a]) for p in base)
        tm = statistics.mean(statistics.mean(stats[p]["ttft"][a]) for p in test if a in stats[p]["ttft"])
        worst = max(worst, tm / bm)
        print(f"agent {a}: mean TTFT base {bm:.3f} s, test {tm:.3f} s, ratio {tm / bm:.4f}")
        nt = min(len(stats[p]["ttft"][a]) for p in base + test)
        per = []
        for t in range(nt):
            b = statistics.mean(stats[p]["ttft"][a][t] for p in base)
            x = statistics.mean(stats[p]["ttft"][a][t] for p in test)
            per.append(x / b)
        print(f"    per turn ratio (test mean / base mean): " + " ".join(f"{x:.3f}" for x in per))
    print(f"worst per-agent mean TTFT ratio: {worst:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
