#!/usr/bin/env python3
"""M3.6 A/B timing harness: runs `maavo-run --exec window --coop --bench-window N` for several kernel variants, alternating
variants run by run (so slow drift hits all of them), and prints the median of the run medians per (variant, N).
usage: m3_6_ab.py --n 1,2,3,4 --prompts chat_1,code_1,math_1 --reps 3 [--gen 96] label=path.co|default ...
Each run's own median ms/pass line is parsed from the tool output; the loadavg after each run is recorded."""
from arm_hashes import hashes
import argparse, os, re, statistics, subprocess, sys, json

ap = argparse.ArgumentParser()
ap.add_argument("--n", default="1,2,3,4")
ap.add_argument("--prompts", default="chat_1,code_1,math_1")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--gen", type=int, default=96)
ap.add_argument("--model", default=os.path.expanduser("~/ai/models/gguf/unsloth-qwen4/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"))
ap.add_argument("--out", default=None, help="write raw per-run medians as json here")
ap.add_argument("variants", nargs="+")
a = ap.parse_args()
Ns = [int(x) for x in a.n.split(",")]
prompts = a.prompts.split(",")
res = {}   # (label, N) -> list of medians
env0 = dict(os.environ)
load = []
for rep in range(a.reps):
    for pr in prompts:
        text = open(f"bench/prompts/{pr}.txt").read()
        for n in Ns:
            for v in a.variants:
                label, _, path = v.partition("=")
                env = dict(env0)
                env.pop("MAAVO_CODE_decode_window", None)
                if path and path != "default":
                    env["MAAVO_CODE_decode_window"] = path
                print(f"rep {rep} {v} SHA256", json.dumps(hashes("build_gpu/maavo-run", env)), flush=True)
                out = subprocess.run(["build_gpu/maavo-run", "--model", a.model, "--prompt", text, "--n", str(a.gen), "--quiet", "--exec", "window", "--coop",
                                      "--bench-window", str(n)], env=env, capture_output=True, text=True).stdout
                m = re.search(r"window N=\d+ ms per pass .*median ([0-9.]+)", out)
                mm = re.search(r"\((\d+) mismatches\)", out)
                if not m or not mm or int(mm.group(1)) != 0:
                    print(f"FAILED {label} N={n} {pr}: {out[-300:]}", file=sys.stderr)
                    continue
                res.setdefault((label, n), []).append(float(m.group(1)))
                load.append(open("/proc/loadavg").read().split()[0])
print(f"# runs per cell: {a.reps * len(prompts)}; loadavg range {min(load)}..{max(load)}")
labels = [v.partition("=")[0] for v in a.variants]
print("N   " + "  ".join(f"{l:>28}" for l in labels))
for n in Ns:
    row = []
    for l in labels:
        xs = res.get((l, n), [])
        row.append(f"{statistics.median(xs):8.3f} ({min(xs):.3f}..{max(xs):.3f})" if xs else "n/a")
    print(f"{n}   " + "  ".join(f"{r:>28}" for r in row))
if a.out:
    json.dump({f"{l}|{n}": v for (l, n), v in res.items()}, open(a.out, "w"))
