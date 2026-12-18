#!/usr/bin/env python3
"""M7.8 interleaved A/B of window code objects on UD-IQ4_XS (expert cache, 4K depth prompt by default): ms per pass at fixed N from maavo-long --mode passes.
usage (hold the GPU lock for the whole call): scripts/gpu_run.sh scripts/bench/m78_ab.py --bin build_m78/maavo-long --ns 1,3 --reps 3 [--lens 4096] label=path.co|default ...
Variants alternate run by run (one engine process per run and variant); prints the per-run means and the median over runs per (variant, N), and the paired difference to the first variant."""
from arm_hashes import hashes
import argparse, glob, os, re, statistics, subprocess, sys, json
ap = argparse.ArgumentParser()
ap.add_argument("--bin", default="build_m78/maavo-long")
ap.add_argument("--ns", default="1,3")
ap.add_argument("--lens", default="4096")
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--runs", type=int, default=2, help="timed runs inside one process")
ap.add_argument("--out", default=None)
ap.add_argument("variants", nargs="+")
a = ap.parse_args()
home = os.path.expanduser("~")
model = glob.glob(home + "/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")[0]
mtp = home + "/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
res = {}   # (label, L, N) -> list of run-process medians (median over the in-process run means)
for rep in range(a.reps):
    for v in a.variants:
        label, _, path = v.partition("=")
        env = dict(os.environ); env.pop("MAAVO_CODE_decode_window", None)
        if path and path != "default": env["MAAVO_CODE_decode_window"] = path
        print(f"rep {rep} {v} SHA256", json.dumps(hashes(a.bin, env)), flush=True)
        cmd = ["scripts/bench/m73_wait_vram.sh", a.bin, "--model", model, "--cache-profile", "bench/results/m2.3/expert_profile_iq4xs.bin", "--mtp-file", mtp,
               "--vram-file", "/sys/class/drm/card1/device/mem_info_vram_used", "--mode", "passes", "--lens", a.lens, "--ns", a.ns, "--runs", str(a.runs),
               "--n", str(a.n), "--warm", "32", "--ctx", "40000"]
        out = subprocess.run(cmd, env=env, capture_output=True, text=True).stdout
        ok = False
        for m in re.finditer(r"PASS L=(\d+) N=(\d+): median of run means ([0-9.]+) ms/pass", out):
            res.setdefault((label, int(m[1]), int(m[2])), []).append(float(m[3])); ok = True
        if not ok: print(f"FAILED {label} rep {rep}: {out[-300:]}", file=sys.stderr)
        print(f"rep {rep} {label}: " + " ".join(f"L={m[1]} N={m[2]} {m[3]}" for m in re.finditer(r"PASS L=(\d+) N=(\d+): median of run means ([0-9.]+)", out)), flush=True)
labels = [v.partition("=")[0] for v in a.variants]
print("\nmedian over %d processes (min..max), ms per pass" % a.reps)
for L in [int(x) for x in a.lens.split(",")]:
    for n in [int(x) for x in a.ns.split(",")]:
        row = []
        for l in labels:
            xs = res.get((l, L, n), [])
            row.append(f"{statistics.median(xs):7.3f} ({min(xs):.3f}..{max(xs):.3f})" if xs else "n/a")
        base = res.get((labels[0], L, n), [])
        diffs = []
        for l in labels[1:]:
            xs = res.get((l, L, n), [])
            d = [x - b for x, b in zip(xs, base)]
            diffs.append(f"{l}-{labels[0]}: {statistics.median(d):+.3f}" if d else "n/a")
        print(f"L={L} N={n}  " + "  |  ".join(f"{l} {r}" for l, r in zip(labels, row)) + "   || " + "  ".join(diffs))
if a.out: json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()}, open(a.out, "w"))
