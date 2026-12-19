#!/usr/bin/env python3
"""Paired sampler microbenchmark. Stop model servers first and hold the GPU lock for the entire batch.

  scripts/gpu_run.sh scripts/bench/ab_sampler.py --log-dir bench/results/sampler_new BUILD_A BUILD_B

Each build directory must contain maavo_gpu_tests and hip/*.co. Use a new log
directory. Each cell compares process medians in microseconds, B minus A.
The draft step includes an explicit stream sync in smpgpu_timing.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

if __package__:
    from . import ab
else:
    import ab

PROFILES = (
    "T=0.7",
    "T=0.7 top_p=0.95",
    "T=0.7 top_k=20 top_p=0.95",
    "T=0.7 top_k=20 top_p=0.95 min_p=0.05 + penalties",
    "greedy + repeat penalty",
)
METRICS = ("plain draw", "draft step", "verify k=2")
ROW = re.compile(r"sampler wall time, median of 200 \[us\]: (.*?) +plain draw (\S+) +draft step (\S+) +verify k=2 (\S+) +\|.*")


def parse(text):
    if ("SKIPPED" in text or "[FAIL]" in text or text.count("[ ok ] smpgpu_timing (") != 1
            or not re.search(r"^1 ran, 0 failed, [0-9.]+ s\s*\Z", text, re.M)):
        raise ValueError("expected one successful smpgpu_timing test")
    rows = {}
    for line in text.splitlines():
        if line.startswith("sampler wall time"):
            match = ROW.fullmatch(line)
            if not match or match[1] in rows:
                raise ValueError(f"malformed or duplicate sampler profile: {line}")
            values = list(map(float, match.groups()[1:]))
            if not all(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f"invalid timing: {line}")
            rows[match[1]] = dict(zip(METRICS, values))
    if tuple(rows) != PROFILES:
        raise ValueError(f"missing, reordered or unknown profiles: {list(rows)}")
    return rows


def summarize(pairs):
    if not pairs:
        raise ValueError("no complete pairs")
    cells = {}
    for profile in PROFILES:
        cells[profile] = {}
        for metric in METRICS:
            a, b = ([pair[arm][profile][metric] for pair in pairs] for arm in "ab")
            d = [y - x for x, y in zip(a, b)]
            cell = dict(A=a, B=b, median_A=statistics.median(a), median_B=statistics.median(b),
                        d=d, mean_d=statistics.mean(d))
            if len(d) >= 2:
                lo, hi = ab.ci_t(d)
                cell.update(t_ci=[lo, hi], boot_ci=ab.ci_boot(d),
                            verdict="B faster" if hi < 0 else "B slower" if lo > 0 else "no difference resolved")
            else:
                cell["verdict"] = "unavailable: paired CI requires at least two pairs"
            cells[profile][metric] = cell
    return cells


def require_lock():
    # gpu_run.sh uses flock(1), which passes its locked file description to the command.
    lock = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "maavo-gpu.lock"
    for fd in Path("/proc/self/fd").iterdir():
        if fd.resolve() == lock.resolve() and fd.exists():
            fcntl.flock(int(fd.name), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
    raise ValueError("run the full batch through scripts/gpu_run.sh")


def run_arm(exe, tag, directory, manifests, sample):
    fingerprint = ab.hashes(str(exe), os.environ)
    if "sampler.co" not in fingerprint or manifests.setdefault(tag[0], fingerprint) != fingerprint:
        raise ValueError(f"{tag}: missing sampler.co or changed artifacts between rounds")
    (directory / f"{tag}.arm.json").write_text(json.dumps(fingerprint, indent=2))
    sample(tag + " start")
    with subprocess.Popen([str(exe), "smpgpu_timing"], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as proc:
        while True:
            sample(tag, proc.pid)
            try:
                output, _ = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                continue
    (directory / f"{tag}.log").write_text(output)
    sample(tag + " end")
    if proc.returncode:
        raise ValueError(f"{tag}: test exited {proc.returncode}")
    if ab.hashes(str(exe), os.environ) != fingerprint:
        raise ValueError(f"{tag}: artifacts changed during execution")
    return parse(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("builds", nargs=2, type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive rounds required")
    require_lock()
    directory = args.log_dir
    directory.mkdir(parents=True, exist_ok=False)
    executables = {arm: build.resolve() / "maavo_gpu_tests" for arm, build in zip("ab", args.builds)}
    manifests, pairs = {}, []

    def sample(stage, child=None):
        load, mem = ab.sysload()
        jobs = ab.competitors(child)
        entry = dict(stage=stage, load=load, mem_kb=mem, competing=jobs,
                     uptime=subprocess.check_output(["uptime"], text=True).strip())
        with (directory / "observations.jsonl").open("a") as log:
            print(json.dumps(entry), file=log)
        if jobs or (stage == "start" and not 0 <= load <= 3):
            raise ValueError(f"discard batch: {entry}")

    sample("start")
    for i in range(args.rounds):
        pair = {}
        for arm in ("ab" if i % 2 == 0 else "ba"):
            tag = f"{arm}{i}"
            print(tag, flush=True)
            pair[arm] = run_arm(executables[arm], tag, directory, manifests, sample)
        pairs.append(pair)
    sample("end")
    cells = summarize(pairs)
    summary = dict(rounds=len(pairs), unit="us", difference="B - A", cells=cells)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for profile, metrics in cells.items():
        for metric, cell in metrics.items():
            print(profile, metric, "mean B - A (us)", cell["mean_d"], "95% t CI", cell.get("t_ci"), cell["verdict"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        sys.exit(f"unavailable: {error}")
