"""Compare complete agent_replay.sh batches (a1 b1 b2 a2 ...), single agent per session.

python3 scripts/bench/compare_replay.py bench/results/m9.7/replay --sessions 3
Each process supplies one observation. Check for competing jobs separately.
With --end-to-end the verdict uses summed client wall time over identical replies,
including request serialization and streaming. It excludes tool execution and time
between requests. TTFT and the first tool delta are diagnostics only.
PI_TOOL_LOOP=1 adds a separate verdict for the Pi process including its tools.
"""
import argparse
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

# Two-sided 97.5% quantiles of Student's t for 1 to 30 degrees of freedom
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


# 95% confidence intervals of the mean of at least two numbers: Student's t, and a percentile bootstrap
def t_interval(d):
    t = T975[len(d) - 2] if len(d) <= 31 else 1.96
    h = t * statistics.stdev(d) / math.sqrt(len(d))
    return [statistics.mean(d) - h, statistics.mean(d) + h]


def bootstrap_interval(d, n=10000, seed=12345):
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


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


def client_reply(r, where, totals):
    wall, first, tool = r["wall_s"], r["ttft_s"], r["first_tool_s"]
    calls = r["tool_calls"]
    require(isinstance(calls, list) and len(calls) == r["n_tool_calls"]
            and (r["finish"] == "tool_calls") == bool(calls), f"{where}: incomplete or inconsistent tool calls")
    require(isinstance(r["content"], str) and isinstance(r["reasoning"], str)
            and (calls or r["content"] or r["reasoning"]), f"{where}: missing reply")
    require(all(type(v) in (float, int) and math.isfinite(v) for v in (first, wall))
            and 0 < first <= wall, f"{where}: invalid client timing")
    totals["wall_s"] += wall
    totals["ttft_s"] += first
    totals["length_stops"] += int(r["finish"] == "length")
    if r["turn"]:
        totals["followup_wall_s"] += wall
        totals["followup_ttft_s"] += first
    if calls:
        require(type(tool) in (float, int) and first <= tool <= wall, f"{where}: invalid tool time")
        totals["tool_turns"] += 1
        totals["first_tool_s"] += tool
        totals["tool_turn_wall_s"] += wall
    else:
        require(tool is None, f"{where}: spurious tool time")
    # Call IDs are generated per request. Preserve order and compare the actual
    # argument strings, including whitespace, since the client sees those bytes.
    ids = set()
    payloads = []
    for call in calls:
        require(all(isinstance(call[k], str) and call[k] for k in ("id", "name", "arguments"))
                and call["id"] not in ids, f"{where}: invalid tool call")
        ids.add(call["id"])
        payloads.append((call["name"], call["arguments"]))
    return r["content"], r["reasoning"], payloads


def read_arm(root, label, sessions, turns, reference, end_to_end=False):
    tokens = 0
    elapsed = 0.0
    client = dict(wall_s=0.0, ttft_s=0.0, followup_wall_s=0.0, followup_ttft_s=0.0, length_stops=0,
                  tool_turns=0, first_tool_s=0.0, tool_turn_wall_s=0.0)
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
            if end_to_end:
                identity["client_reply"] = client_reply(r, where, client)
            first = reference.setdefault((session, turn), identity)
            for key, value in identity.items():
                require(first[key] == value, f"{where}: {key} mismatch against a1")
            tokens += s["gen"] - 1
            elapsed += t["decode"]
    result = {"decode_ms": elapsed, "decode_tokens": tokens, "ms_per_token": elapsed / tokens}
    if end_to_end:
        result["client_totals"] = client
    return result


def compare(root, sessions, turns=1, pairs=2, end_to_end=False):
    require(min(sessions, turns, pairs) > 0, "sessions, turns and pairs must be positive")
    rounds = range(1, pairs + 1)
    labels = [f"{arm}{i}" for i in rounds for arm in ("ab" if i % 2 else "ba")]
    session_ids = range(1, sessions + 1)
    load, peak = check_batch(root, labels, session_ids)
    if end_to_end:
        require(peak <= 3, f"invalid end-to-end batch: peak logged load {peak} exceeds 3")
    manifests, arms, reference = {}, {}, {}
    for label in labels:
        manifest = json.loads((root / f"{label}.arm.json").read_text())
        require("exe" in manifest and any(k.endswith(".co") for k in manifest)
                and all(v["path"] and re.fullmatch("[0-9a-f]{64}", v["sha256"]) for v in manifest.values()),
                f"{label}: invalid arm manifest")
        require(manifests.setdefault(label[0], manifest) == manifest, f"{label}: build manifest changed")
        arms[label] = read_arm(root, label, session_ids, turns, reference, end_to_end)
    metric = "wall_s" if end_to_end else "ms_per_token"

    def value(label):
        arm = arms[label]
        return arm["client_totals"][metric] if end_to_end else arm[metric]

    d = [value(f"b{i}") - value(f"a{i}") for i in rounds]
    result = {"start_load": load, "peak_logged_load": peak, "competing_jobs": "not recorded by agent_replay.sh",
              "sessions_per_arm": sessions, "turns_per_session": turns, "arms": arms,
              "metric": metric, f"paired_B_minus_A_{metric}": d, "mean_delta": statistics.mean(d)}
    intervals(result, d)
    if end_to_end and (any(root.glob("*.pi.json")) or "after Pi:" in (root / "batch.log").read_text()):
        result["pi_tool_loop"] = compare_pi(root, labels, rounds)
    return result


def intervals(result, d):
    if len(d) < 2:
        result["note"] = "unavailable: paired CI requires at least two complete pairs"
    else:
        lo, hi = t_interval(d)
        result.update(t_ci95=[lo, hi], bootstrap_ci95=bootstrap_interval(d),
                      verdict="B faster" if hi < 0 else "B slower" if lo > 0 else "no difference resolved")


def compare_pi(root, labels, rounds):
    require({p.name for p in root.glob("*.pi.json")} == {f"{label}.pi.json" for label in labels},
            "missing or unexpected Pi runs")
    wall, reference = {}, []
    for label in labels:
        run = json.loads((root / f"{label}.pi.json").read_text())
        require(type(run["wall_ns"]) is int and run["wall_ns"] > 0, f"{label}: invalid Pi wall time")
        require(run["answer"] == "maple river stone" and len(run["turns"]) == 4, f"{label}: incomplete Pi run")
        identity = []
        for t in run["turns"]:
            require(all(re.fullmatch(r"u[0-9]+", t[k]) for k in ("prompt_hash", "generated_hash"))
                    and 0 <= t["reused"] < t["prompt"] and 0 < t["dec_rounds"] <= t["gen"],
                    f"{label}: invalid Pi turn")
            identity.append(tuple(t[k] for k in ("prompt", "reused", "gen", "prompt_hash", "generated_hash", "dec_rounds")))
        if not reference:
            reference = identity
        require(reference == identity, f"{label}: Pi token or round mismatch")
        wall[label] = run["wall_ns"]
    d = [wall[f"b{i}"] - wall[f"a{i}"] for i in rounds]
    result = {"wall_ns": wall, "paired_B_minus_A_ns": d, "mean_delta_ns": statistics.mean(d)}
    intervals(result, d)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sessions", type=int, required=True)
    parser.add_argument("--turns", type=int, default=1)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--end-to-end", action="store_true", help="compare total client seconds and verify streamed replies")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(**vars(args)), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        sys.exit(f"unavailable: {error}")
