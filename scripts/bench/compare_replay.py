"""Compare complete agent_replay.sh batches (a1 b1 b2 a2 ...), single agent per session.

python3 scripts/bench/compare_replay.py bench/results/m9.7/replay --sessions 3
Each process supplies one observation. Check for competing jobs separately.
"""
import argparse
import json
import math
from pathlib import Path
import re
import runpy
import statistics
import sys

ab = runpy.run_path(str(Path(__file__).with_name("ab.py")))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_batch(root, labels, sessions):
    lines = (root / "batch.log").read_text().splitlines()
    starts = [line for line in lines if "batch start:" in line]
    require(len(starts) == 1 and starts[0] == lines[0] and "batch end:" in lines[-1]
            and sum("batch end:" in line for line in lines) == 1, "expected one complete batch")
    loads = [float(line.split(": load ")[1].split()[0]) for line in lines if ": load " in line]
    require(": load " in lines[0] and 0 <= loads[0] <= 3, f"invalid batch start: {lines[0]}")
    expected = []
    for label in labels:
        expected.append(f"{label} (warm) before server start")
        expected.extend(f"{label} session {s}: client exit 0" for s in sessions)
    events = [line.split("] ", 1)[1].split(": load ")[0] for line in lines
              if "before server start" in line or "client exit" in line]
    require(events == expected, "wrong arm order, missing sessions or failed client")
    for pattern, names in [("*.arm.json", {f"{l}.arm.json" for l in labels}),
                           ("*_s*.jsonl", {f"{l}_s{s}.jsonl" for l in labels for s in sessions})]:
        diff = {p.name for p in root.glob(pattern)} ^ names
        require(not diff, f"missing or unexpected files: {sorted(diff)}")
    return loads[0], max(loads)


def read_arm(root, label, sessions, turns, reference):
    tokens = 0
    elapsed = 0.0
    for session in sessions:
        name = f"{label}_s{session}"
        rows = (root / f"{name}.jsonl").read_text().splitlines()
        require(len(rows) == turns, f"{name}: expected {turns} turns")
        for turn, line in enumerate(rows):
            r = json.loads(line)
            where = f"{name} turn {turn}"
            require((r["label"], r["agent"], r["turn"]) == (name, 0, turn), f"{where}: wrong identity")
            s, t, u = r["server"], r["timing"], r["usage"]
            require(r["finish"] in ("stop", "length", "tool_calls"), f"{where}: invalid finish")
            require(all(type(s[k]) is int for k in ("prompt", "gen", "reused"))
                    and s["prompt"] == u["prompt_tokens"] > 0 and s["gen"] == u["completion_tokens"] > 1
                    and s["reused"] == u["prompt_tokens_details"]["cached_tokens"]
                    and 0 <= s["reused"] <= s["prompt"], f"{where}: invalid token counts")
            require(0 < t["dec_rounds"] <= s["gen"] and float(t["dec_rounds"]).is_integer()
                    and math.isfinite(t["decode"]) and t["decode"] > 0, f"{where}: invalid rounds or decode ms")
            for key in ("prompt_hash", "generated_hash"):
                require(re.fullmatch(r"u[0-9]+", t[key]), f"{where}: invalid {key}")
            identity = {k: s[k] for k in ("prompt", "gen", "reused")}
            identity["sampling"] = r.get("sampling")
            identity.update({k: t[k] for k in ("prompt_hash", "generated_hash", "dec_rounds")}, finish=r["finish"])
            first = reference.setdefault((session, turn), identity)
            for key, value in identity.items():
                require(first[key] == value, f"{where}: {key} mismatch against a1")
            tokens += s["gen"] - 1
            elapsed += t["decode"]
    return {"decode_ms": elapsed, "decode_tokens": tokens, "ms_per_token": elapsed / tokens}


def compare(root, sessions, turns=1, pairs=2):
    require(min(sessions, turns, pairs) > 0, "sessions, turns and pairs must be positive")
    rounds = range(1, pairs + 1)
    labels = [f"{arm}{i}" for i in rounds for arm in ("ab" if i % 2 else "ba")]
    session_ids = range(1, sessions + 1)
    load, peak = check_batch(root, labels, session_ids)
    manifests, arms, reference = {}, {}, {}
    for label in labels:
        manifest = json.loads((root / f"{label}.arm.json").read_text())
        require("exe" in manifest and any(k.endswith(".co") for k in manifest)
                and all(v["path"] and re.fullmatch("[0-9a-f]{64}", v["sha256"]) for v in manifest.values()),
                f"{label}: invalid arm manifest")
        require(manifests.setdefault(label[0], manifest) == manifest, f"{label}: build manifest changed")
        arms[label] = read_arm(root, label, session_ids, turns, reference)
    d = [arms[f"b{i}"]["ms_per_token"] - arms[f"a{i}"]["ms_per_token"] for i in rounds]
    result = {"start_load": load, "peak_logged_load": peak, "competing_jobs": "not recorded by agent_replay.sh",
              "sessions_per_arm": sessions, "turns_per_session": turns, "arms": arms,
              "paired_B_minus_A_ms_per_token": d, "mean_delta": statistics.mean(d)}
    if pairs < 2:
        result["note"] = "unavailable: paired CI requires at least two complete pairs"
    else:
        lo, hi = ab["ci_t"](d)
        result.update(t_ci95=[lo, hi], bootstrap_ci95=ab["ci_boot"](d),
                      verdict="B faster" if hi < 0 else "B slower" if lo > 0 else "no difference resolved")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        sys.exit(f"unavailable: {error}")
