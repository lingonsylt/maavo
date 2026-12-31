#!/usr/bin/env python3
"""Prompt set of maavo-round-replay: agent-like conversations of about 20K, 30K and 38K tokens built from this repository's files.

Per depth there is one shared base (system prompt with project documents, a first task, some tool results) and four tails (a different file and question each), so that
the replay restores a prefix checkpoint inside the base and prefills only the tail, as an agent turn does. Messages are separated by lines "@@@ <role>".
Usage: round_prompts.py <outdir>"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "bench"))
import agent_replay as ar

DEPTHS = {"20k": 17000, "30k": 27000, "38k": 35000}
BASE_FILES = ["src/models/qwen4/server/engine_backend.cpp", "src/models/qwen4/engine/prefill.cpp", "src/models/qwen4/engine/expert_cache.cpp", "docs/reports/task_m7.1_report.md", "src/server/http.cpp"]
TAILS = [("src/models/qwen4/engine/spec.cpp", "Explain step by step how this decode loop works, which state it keeps between rounds, and list three risks with a concrete example for each."),
         ("src/core/sampling.h", "Describe the sampling semantics defined here in your own words, then write a small Python program that demonstrates top-k followed by top-p on a list of logits."),
         ("scripts/bench/agent_replay.py", "Review this script like a senior engineer: what does it measure, what could bias the result, and which changes would you make? Show short code for the most important change."),
         ("src/models/qwen4/engine/expert_cache.h", "Summarise the design of this cache for a new team member, then compare its policy with plain LRU and explain when each one is better.")]


def cut(path, chars):
    try:
        return ar.read(path)[:chars]
    except OSError as e:
        sys.exit(f"unavailable: {e}")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for name, base_tok in DEPTHS.items():
        budget = int(base_tok * ar.CHARS_PER_TOKEN)
        sys_part = ar.build_system(min(base_tok // 2, 12000))
        msgs = [("system", sys_part), ("user", ar.FIRST_TASK)]
        left = budget - len(sys_part)
        for f in BASE_FILES:
            if left < 2000:
                break
            t = cut(f, min(left, 24000))
            left -= len(t)
            msgs.append(("assistant", f"I will read {f} next."))
            msgs.append(("user", f"Content of {f}:\n{t}"))
        for i, (f, q) in enumerate(TAILS):
            m = msgs + [("assistant", "I have read the files so far. What should I look at next?"), ("user", f"Content of {f}:\n{cut(f, 9000)}\n\n{q}")]
            with open(os.path.join(out, f"{name}_{i}.txt"), "w", encoding="utf-8") as o:
                for role, text in m:
                    o.write(f"@@@ {role}\n{text}\n")


main()
