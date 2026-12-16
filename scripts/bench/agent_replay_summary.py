#!/usr/bin/env python3
"""Summary of agent-replay sessions (task M9.3): one line per jsonl file written by scripts/bench/agent_replay.py.
Totals over the turns of a session (all from the server's timing lines): new prompt tokens and prefill ms (and their ratio), generated tokens and
decode ms (decode tok/s = sum(gen - 1) / sum(decode)), TTFT sum, host engram gather time in prefill (pf_prep_ms) and decode (dec_gather_ms), the
prestage helper's own time (dec_prestage_ms, hidden under the MTP draft) and how long the window waited for it, checkpoint time (pf_end_ckpt_ms +
end), time outside prefill and decode (req_total - prefill - decode), major page faults of the whole process (setup + prefill + decode + end).
    agent_replay_summary.py FILE.jsonl...
"""
import json
import sys


def main():
    cols = ("session", "turns", "new_tok", "prefill_ms", "pf_tok/s", "gen", "decode_ms", "dec_tok/s", "ttft_s", "pf_prep_ms", "dec_gather_ms",
            "prestage_ms", "prestage_wait", "ckpt_ms", "outside_ms", "majflt")
    print(" ".join(f"{c:>13}" for c in cols))
    for path in sys.argv[1:]:
        recs = [json.loads(l) for l in open(path)]
        S = {k: 0.0 for k in cols[2:]}
        for r in recs:
            s, t = r.get("server") or {}, r.get("timing") or {}
            S["new_tok"] += s.get("prompt", 0) - s.get("reused", 0)
            S["prefill_ms"] += t.get("prefill", 0)
            S["gen"] += max(0, s.get("gen", 0) - 1)
            S["decode_ms"] += t.get("decode", 0)
            S["ttft_s"] += r.get("ttft_s") or 0
            S["pf_prep_ms"] += t.get("pf_prep_ms", 0)
            S["dec_gather_ms"] += t.get("dec_gather_ms", 0)
            S["prestage_ms"] += t.get("dec_prestage_ms", 0)
            S["prestage_wait"] += t.get("dec_prestage_wait_ms", 0)
            S["ckpt_ms"] += t.get("pf_end_ckpt_ms", 0) + t.get("end", 0) + t.get("pf_hook_ms", 0)
            S["outside_ms"] += t.get("req_total", 0) - t.get("prefill", 0) - t.get("decode", 0)
            S["majflt"] += sum(t.get(k, 0) for k in ("setup_majflt", "prefill_majflt", "decode_majflt", "end_majflt"))
        S["pf_tok/s"] = S["new_tok"] * 1000.0 / S["prefill_ms"] if S["prefill_ms"] else 0
        S["dec_tok/s"] = S["gen"] * 1000.0 / S["decode_ms"] if S["decode_ms"] else 0
        name = path.rsplit("/", 1)[-1].replace(".jsonl", "")
        row = [name, len(recs)] + [round(S[c], 3) if isinstance(S[c], float) and S[c] != int(S[c]) else int(S[c]) for c in cols[2:]]
        print(" ".join(f"{str(x):>13}" for x in row))


if __name__ == "__main__":
    main()
