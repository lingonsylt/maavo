#!/usr/bin/env python3
"""M7.14 paired, interleaved A/B of two window-kernel variants: the project's standard keep test (MASTER_PLAN keep rule, 2026-12-15).

usage (hold the GPU lock for the whole call, never per run):
  scripts/gpu_run.sh scripts/bench/ab.py [--bin build_x/maavo-long] [--rounds 6] [--ns 1,2,3,4] [--lens 4096] [--out FILE.json] A=<spec> B=<spec>

A variant <spec> is one of
  default            the kernel embedded in --bin
  path/to/x.co       a window code object, loaded with MAAVO_CODE_decode_window=<path> by --bin
  bin:path/to/maavo-long[@x.co]   another binary (optionally with a code object)
Extra environment for one variant: append "+VAR=value" (repeatable), e.g. B=default+MAAVO_NO_NS_KERNELS=1.

Protocol:
  * K rounds. Each round runs one engine process per variant, in the order AB in even rounds and BA in odd rounds (ABBA blocks cancel linear drift).
  * One process = maavo-long --mode passes at depth --lens, fixed N in --ns, --runs timed runs of --n passes each (after --warm warm-up passes).
    The sample of a process is its "median of run means" ms per pass, per (L, N).
  * Pair i = (A_i, B_i) of round i. Reported per (L, N): median of A and B, the paired differences d_i = B_i - A_i, their mean,
    and two 95% confidence intervals of the mean difference: Student t (df = K - 1) and a paired percentile bootstrap (10000 resamples, fixed seed).
  * Verdict per cell: "B faster" / "B slower" when the t interval excludes zero (the bootstrap interval is printed as a cross-check), else "no difference resolved".

Noise floor: run with A=default B=default (identical kernels); the CI half-width of that run is the resolution of the test.
"""
import argparse, glob, json, math, os, random, re, statistics, subprocess, sys, time

# two-sided 97.5% Student t quantiles, df 1..30
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return T975[df - 1] if df <= 30 else 1.96


def parse_variant(v, default_bin):
    label, _, spec = v.partition("=")
    parts = spec.split("+")
    base, extra = parts[0], {}
    for p in parts[1:]:
        k, _, val = p.partition("=")
        extra[k] = val
    binp, co = default_bin, None
    if base.startswith("bin:"):
        rest = base[4:]
        binp, _, co = rest.partition("@")
        co = co or None
    elif base and base != "default":
        co = base
    return {"label": label, "bin": binp, "co": co, "env": extra, "spec": spec}


def run_one(var, a, model, mtp):
    env = dict(os.environ)
    env.pop("MAAVO_CODE_decode_window", None)
    if var["co"]:
        env["MAAVO_CODE_decode_window"] = var["co"]
    env.update(var["env"])
    cmd = ["scripts/bench/m73_wait_vram.sh", var["bin"], "--model", model, "--cache-profile", "bench/results/m2.3/expert_profile_iq4xs.bin", "--mtp-file", mtp,
           "--vram-file", "/sys/class/drm/card1/device/mem_info_vram_used", "--mode", "passes", "--lens", a.lens, "--ns", a.ns, "--runs", str(a.runs),
           "--n", str(a.n), "--warm", str(a.warm), "--ctx", str(a.ctx)]
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    out = {}
    for m in re.finditer(r"PASS L=(\d+) N=(\d+): median of run means ([0-9.]+) ms/pass", p.stdout):
        out[(int(m[1]), int(m[2]))] = float(m[3])
    if not out:
        print(f"FAILED {var['label']} (exit {p.returncode}): {p.stdout[-400:]} {p.stderr[-400:]}", file=sys.stderr, flush=True)
    return out, time.time() - t0, p.stdout


def ci_t(d):
    k = len(d)
    if k < 2:
        return float("nan"), float("nan")
    m, s = statistics.mean(d), statistics.stdev(d)
    h = t975(k - 1) * s / math.sqrt(k)
    return m - h, m + h


def ci_boot(d, n=10000, seed=12345):
    if len(d) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    ms = sorted(statistics.mean(rng.choices(d, k=len(d))) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def sysload():
    # (1-min load average, MemAvailable in kB) for the batch log
    la = float(open("/proc/loadavg").read().split()[0])
    mem = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    return la, mem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="build_m714/maavo-long")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--ns", default="1,2,3,4")
    ap.add_argument("--lens", default="4096")
    ap.add_argument("--n", type=int, default=96, help="timed passes per run")
    ap.add_argument("--runs", type=int, default=2, help="timed runs inside one process")
    ap.add_argument("--warm", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=40000)
    ap.add_argument("--out", default=None, help="JSON with every sample")
    ap.add_argument("--log-dir", default=None, help="keep each process' stdout here")
    ap.add_argument("--max-load", type=float, default=3.0, help="the batch is marked invalid when the 1-min load average exceeds this at its start, after any round, or at its end")
    ap.add_argument("variants", nargs=2)
    a = ap.parse_args()
    home = os.path.expanduser("~")
    model = glob.glob(home + "/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")[0]
    mtp = home + "/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
    V = [parse_variant(v, a.bin) for v in a.variants]
    for v in V:
        if not os.path.exists(v["bin"]):
            sys.exit(f"binary not found: {v['bin']}")
        if v["co"] and not os.path.exists(v["co"]):
            sys.exit(f"code object not found: {v['co']}")
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)
    cells = [(int(L), int(n)) for L in a.lens.split(",") for n in a.ns.split(",")]
    samples = {v["label"]: [] for v in V}   # per round: {cell: ms}
    t_start = time.time()
    loads = []
    la0, mem0 = sysload()
    loads.append(la0)
    print(f"batch start {time.strftime('%H:%M:%S')} load {la0:.2f} MemAvailable {mem0} kB", flush=True)
    for r in range(a.rounds):
        order = V if r % 2 == 0 else V[::-1]
        got = {}
        for v in order:
            res, dt, stdout = run_one(v, a, model, mtp)
            got[v["label"]] = res
            if a.log_dir:
                open(os.path.join(a.log_dir, f"r{r}_{v['label']}.txt"), "w").write(stdout)
            print(f"round {r} {v['label']} ({dt:.0f} s): " + " ".join(f"N={c[1]} {res.get(c, float('nan')):.3f}" for c in cells), flush=True)
        for v in V:
            samples[v["label"]].append(got[v["label"]])
        lr, mr = sysload()
        loads.append(lr)
        print(f"  after round {r}: load {lr:.2f} MemAvailable {mr} kB", flush=True)
    la1, mem1 = sysload()
    loads.append(la1)
    valid = max(loads) <= a.max_load
    print(f"batch end {time.strftime('%H:%M:%S')} load {la1:.2f} MemAvailable {mem1} kB; max load {max(loads):.2f} -> "
          + ("valid" if valid else f"INVALID (load above {a.max_load}): discard this batch"), flush=True)
    la, lb = V[0]["label"], V[1]["label"]
    print(f"\n{a.rounds} rounds (ABBA order), {time.time() - t_start:.0f} s. ms per pass; d = {lb} - {la}; 95% CI of the mean d (t, df={a.rounds - 1}; paired bootstrap)")
    print(f"{'L':>6} {'N':>2} | {la + ' med':>10} {lb + ' med':>10} | {'mean d':>8} {'t CI':>21} {'boot CI':>21} | {'d>0':>4}/{'n':<3} | verdict")
    summary = {}
    for c in cells:
        A = [s.get(c) for s in samples[la]]
        B = [s.get(c) for s in samples[lb]]
        pairs = [(x, y) for x, y in zip(A, B) if x is not None and y is not None]
        if not pairs:
            print(f"{c[0]:>6} {c[1]:>2} | n/a")
            continue
        d = [y - x for x, y in pairs]
        md = statistics.mean(d)
        lo, hi = ci_t(d)
        blo, bhi = ci_boot(d)
        verdict = "no difference resolved"
        if hi < 0:
            verdict = f"{lb} faster"
        elif lo > 0:
            verdict = f"{lb} slower"
        npos = sum(1 for x in d if x > 0)
        print(f"{c[0]:>6} {c[1]:>2} | {statistics.median([p[0] for p in pairs]):10.3f} {statistics.median([p[1] for p in pairs]):10.3f} | {md:+8.3f} [{lo:+8.3f},{hi:+8.3f}] [{blo:+8.3f},{bhi:+8.3f}] | {npos:>4}/{len(d):<3} | {verdict}")
        summary[f"{c[0]}|{c[1]}"] = {"A": [p[0] for p in pairs], "B": [p[1] for p in pairs], "d": d, "mean_d": md, "t_ci": [lo, hi], "boot_ci": [blo, bhi], "verdict": verdict}
    if a.out:
        json.dump({"variants": V, "args": vars(a), "valid": valid, "loads": loads, "mem_kb": [mem0, mem1], "cells": summary}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
