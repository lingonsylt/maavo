#!/usr/bin/env python3
"""Compare agent replay JSONL by agent and turn. Ignore random tool-call IDs."""
import argparse
import json


def load(path):
    rows = {}
    with open(path) as src:
        for i, line in enumerate(src, 1):
            row = json.loads(line)
            key = row["agent"], row["turn"]
            if key in rows:
                raise ValueError(f"{path}: duplicate {key}")
            calls = [(c["name"], c["arguments"]) for c in row["tool_calls"]]
            timing = row.get("timing", {})
            rows[key] = (i, (row["content"], row["reasoning"], calls, row["finish"]),
                         timing.get("prompt_hash"), timing.get("generated_hash"))
    if not rows:
        raise ValueError(f"{path}: empty replay")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--legacy", action="store_true", help="compare old logs without token hashes")
    args = parser.parse_args()
    a, b = load(args.a), load(args.b)
    if a.keys() != b.keys():
        raise ValueError(f"unmatched turns {a.keys() ^ b.keys()}")
    if args.legacy:
        print("Token comparison unavailable: legacy mode")
    failed = 0
    for key, x in a.items():
        y = b[key]
        fields = ["reply"] if args.legacy else ["reply", "prompt_hash", "generated_hash"]
        bad = [name for i, name in enumerate(fields, 1) if x[i] is None or x[i] != y[i]]
        if bad:
            failed += 1
            print(f"row {x[0]} vs {y[0]}, agent/turn {key}: {', '.join(bad)}")
    print(f"{len(a) - failed} of {len(a)} matched")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
