#!/usr/bin/env python3
"""Two servers in turns on the same agent sessions, and what changes from one to the other.

  scripts/timing_run.sh scripts/bench/server_ab.py OUT 'COMMAND A' 'COMMAND B' [--order ABBAABBA] [--turns 20] [--sys-tokens 8000]
  scripts/bench/server_ab.py OUT                    evaluates the files in OUT again

A command starts a server, for example 'scripts/serve.sh build --wgs 52 --vram-room 3072 --cache-reserve 5120 --spec 4 --spec-adaptive'. --port is added to it. For a server of another
checkout, start the program itself: 'env -C ../other VAR=1 build/maavo-server --model FILE ...'.

Every process serves one session of agent_replay.py. Neighbours in the order are a pair. They get the same seed, so the same first prompt and the same tool results. Their replies can differ,
and with them the time per token: about 5% from pair to pair for replies of 300 tokens. The intervals are Student's t over the turns, from the logarithms of the ratios.
"""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

from compare_replay import t_interval
from prefill_ab import ROOT, wait_for_card


def session(command, a, out, seed):
    wait_for_card()
    url, log = f"http://127.0.0.1:{a.port}", out.with_suffix(".log")
    server = subprocess.Popen(shlex.split(command) + ["--port", str(a.port)], cwd=ROOT, stdout=log.open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(240):
            if server.poll() is not None:
                sys.exit(f"the server ended, see {log}")
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read()
                break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit(f"the server does not answer, see {log}")
        replay = [sys.executable, str(ROOT / "scripts/bench/agent_replay.py"), "--url", url, "--turns", str(a.turns), "--seed", str(seed), "--sys-tokens", str(a.sys_tokens), "--tool-min", "500",
                  "--tool-max", "2500", "--min-final-tokens", "0", "--server-log", str(log), "--out", str(out)]
        if subprocess.run(replay, cwd=ROOT, stdout=out.with_suffix(".txt").open("w"), stderr=subprocess.STDOUT).returncode:
            sys.exit(f"the session failed, see {out.with_suffix('.txt')}")
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        server.wait(60)


def load(out):
    """{arm: {(pair, turn): what the server says about the request}}"""
    arms = {"A": {}, "B": {}}
    for f in sorted(out.glob("*.jsonl")):
        i, arm = f.stem.split("_")
        for line in f.read_text().splitlines():
            r = json.loads(line)
            s, t = r["server"], r["timing"]
            arms[arm][int(i) // 2, r["turn"]] = {"tokens": s["gen"] - 1, "decode": t["decode"], "rounds": t.get("dec_rounds", 0), "prefill": t["prefill"], "request": t["req_total"]}
    return arms


def report(arms):
    pairs = sorted(set(arms["A"]) & set(arms["B"]))
    replies = [p for p in pairs if min(arms[arm][p]["tokens"] for arm in "AB") >= 30]   # shorter ones say little about the speed
    for what, value, of in (("time per token", lambda r: r["decode"] / r["tokens"], replies), ("prefill, first turns", lambda r: r["prefill"], [p for p in pairs if p[1] == 0]),
                            ("prefill, later turns", lambda r: r["prefill"], [p for p in pairs if p[1] > 0]), ("whole request", lambda r: r["request"], pairs)):
        if len(of) < 2:
            continue
        a, b = ([value(arms[arm][p]) for p in of] for arm in "AB")
        change = [math.log(y / x) for x, y in zip(a, b)]
        low, high = t_interval(change)
        mean, low, high = (100 * (math.exp(v) - 1) for v in (statistics.mean(change), low, high))
        print(f"{what}: A {statistics.mean(a):.3f} ms, B {statistics.mean(b):.3f} ms, B against A {mean:+.2f}% [{low:+.2f}, {high:+.2f}], {len(of)} pairs")
    for arm in "AB":
        tokens, ms, rounds = (sum(arms[arm][p][k] for p in replies) for k in ("tokens", "decode", "rounds"))
        if tokens:
            print(f"{arm}: {tokens} tokens at {1000 * tokens / ms:.1f} tokens/s" + (f", {tokens / rounds:.3f} per round of {ms / rounds:.3f} ms" if rounds else ""))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("commands", nargs="*", metavar="COMMAND")
    p.add_argument("--order", default="ABBA")
    p.add_argument("--turns", type=int, default=20)
    p.add_argument("--sys-tokens", type=int, default=8000)
    p.add_argument("--seed", type=int, default=9300)
    p.add_argument("--port", type=int, default=8097)
    a = p.parse_args()
    a.out = a.out.resolve()
    if len(a.commands) not in (0, 2) or len(a.order) % 2 or set(a.order[::2] + a.order[1::2]) - set("AB") or any(x == y for x, y in zip(a.order[::2], a.order[1::2])):
        p.error("two commands, and an order of pairs such as ABBA")
    if a.commands:
        a.out.mkdir(parents=True)   # never on top of other results
        for i, arm in enumerate(a.order):
            session(a.commands["AB".index(arm)], a, a.out / f"{i}_{arm}.jsonl", a.seed + 100 * (i // 2))
    report(load(a.out))


if __name__ == "__main__":
    main()
