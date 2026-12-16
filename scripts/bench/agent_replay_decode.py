#!/usr/bin/env python3
"""Decode A/B driver (task M9.3): sends a fixed set of short prompts to a running maavo-server and reports the decode speed of each
from the server's own log ("[req N] ..." and "[req N] timing ..." lines), so that server configurations (e.g. --hip-sched, --no-spec)
can be compared request by request. Greedy (temperature 0) by default, so the generated text is the same in every configuration of one
build (the script prints a hash of each output; a configuration that changes the text is reported). --sampled uses the server's default
sampling with a fixed seed per prompt instead.
Output: one JSON object per request in --out.
"""
import argparse
import hashlib
import http.client
import json
import os
import re
import sys
import time
import urllib.parse

PROMPTS = [
    "Explain in detail how a hash table handles collisions, with examples in C.",
    "Write a Python function that parses an INI file without using configparser, with comments.",
    "Describe the steps of the TCP three-way handshake and what can go wrong at each step.",
    "Write a bash script that finds the ten largest files under a directory and prints their sizes in MiB.",
    "Explain the difference between processes and threads on Linux, including memory and scheduling.",
    "Write a C++ class for a fixed-size ring buffer with push, pop and iteration, and explain the design.",
]


def post(url, body, timeout):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return json.loads(data)


TIM_RE = re.compile(r"^\[req (\d+)\] timing (.*)$")


def last_timing(log):
    last = None
    with open(log, errors="replace") as f:
        for line in f:
            m = TIM_RE.match(line)
            if m:
                last = (int(m.group(1)), m.group(2))
    if not last:
        return None, {}
    d = {}
    for kv in re.sub(r"[()]", " ", last[1]).split():
        if "=" in kv:
            k, v = kv.split("=", 1)
            try:
                d[k] = float(v)
            except ValueError:
                d[k] = v
    return last[0], d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--warmup", type=int, default=1, help="unrecorded requests first")
    a = ap.parse_args()
    recs = []
    with open(a.out, "w") as out:
        for i in range(a.warmup):
            post(a.url, {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16, "temperature": 0, "enable_thinking": False}, 600)
        for i, p in enumerate(PROMPTS):
            body = {"messages": [{"role": "user", "content": p}], "max_tokens": a.max_tokens, "enable_thinking": False}
            if a.sampled:
                body["seed"] = 1000 + i
            else:
                body["temperature"] = 0
            r = post(a.url, body, 600)
            time.sleep(0.2)
            rid, tm = last_timing(a.server_log)
            text = r["choices"][0]["message"].get("content") or ""
            gen = r["usage"]["completion_tokens"]
            dec = tm.get("decode")
            rec = {"label": a.label, "prompt": i, "gen": gen, "decode_ms": dec, "tok_s": (gen - 1) * 1000.0 / dec if dec and gen > 1 else None,
                   "hash": hashlib.sha256(text.encode()).hexdigest()[:16], "timing": tm, "req": rid}
            recs.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"{a.label} prompt {i}: gen {gen} decode {dec} ms tok/s {rec['tok_s'] and round(rec['tok_s'], 2)} "
                  f"win_wait {tm.get('dec_win_wait_ms')} gather {tm.get('dec_gather_ms')} hash {rec['hash']}", flush=True)


if __name__ == "__main__":
    main()
