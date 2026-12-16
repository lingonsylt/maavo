#!/usr/bin/env python3
"""M9.4: per-turn decode breakdown from an agent_replay jsonl (timing.dec_* fields). Usage: m94_turns.py file.jsonl [...]"""
import json, sys
for f in sys.argv[1:]:
    print(f)
    print(" turn  gen  decode_ms  ms/tok  win_ms draft_ms rollb_ms cb_ms  other_ms other/rnd_us gather_ms/win_us  minflt  rounds")
    for l in open(f):
        r = json.loads(l); t = r.get("timing", {})
        if "dec_win_ms" not in t: continue
        d = t["decode"]; g = r["usage"]["completion_tokens"]; o = d - t["dec_win_ms"] - t["dec_draft_ms"] - t["dec_rollback_ms"] - t["dec_callback_ms"]
        rd = max(t["dec_rounds"], 1)
        print(f"{r['turn']:5d} {g:4d} {d:9.1f} {d/max(g,1):7.2f} {t['dec_win_ms']:7.1f} {t['dec_draft_ms']:8.1f} {t['dec_rollback_ms']:8.1f} {t['dec_callback_ms']:5.1f} {o:9.1f} {1000*o/rd:11.0f} {t['dec_gather_ms']:8.1f}/{1000*t['dec_gather_ms']/max(t['dec_windows'],1):4.0f} {t['dec_gather_minflt']:7.0f} {rd:6.0f}")
