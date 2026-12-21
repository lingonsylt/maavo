"""Compare two decode_window_spec objects in alternating, fresh processes.

Build bench/mtp_study/window_replay.cpp and run through scripts/gpu_run.sh.
See docs/reports/task_m7.20_report.md. Use --summarize DIR to recompute
timings from logs alone. This cannot verify process exits or batch conditions.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

if __package__:
    from . import ab, ab_sampler
else:
    import ab
    import ab_sampler

TASKS = ("chat", "code", "math")
MODES = ("sampled k=2", "adaptive greedy")


def parse(path):
    ids, timings = {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("ids "):
            _, task, mode, *tokens = line.split()
            key = task, int(mode)
            if key in ids or len(tokens) != 96:
                raise ValueError(f"{path}: invalid token sequence for {key}")
            ids[key] = tuple(map(int, tokens))
        if line.startswith("timed "):
            _, task, mode, index, seconds, _, _, k1, k2, k3 = line.split()
            key = task, int(mode), int(index)
            value = float(seconds)
            if key in timings or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: invalid timing for {key}")
            rounds = tuple(map(int, (k1, k2, k3)))
            if min(rounds) < 0 or not any(rounds):
                raise ValueError(f"{path}: invalid draft counts for {key}")
            if key[1] == 0 and (rounds[0] or rounds[2]):
                raise ValueError(f"{path}: expected two drafts")
            # Every fresh adaptive controller probes each draft length once.
            if key[1] == 1 and not all(rounds):
                raise ValueError(f"{path}: missing adaptive draft length")
            timings[key] = value
    expected = {(t, m) for t in TASKS for m in range(2)}
    if ids.keys() != expected or timings.keys() != {(t, m, i) for t, m in expected for i in range(3)}:
        raise ValueError(f"{path}: incomplete or unexpected replay")
    return ids, timings


def summarize(directory):
    logs = sorted(directory.glob("*.log"))
    count = len(logs) // 2
    if count < 2 or {p.stem for p in logs} != {f"{i}{arm}" for i in range(count) for arm in "AB"}:
        raise ValueError("need at least two complete consecutive pairs")
    reference = None
    samples = {}
    for path in logs:
        ids, samples[path.stem] = parse(path)
        if reference is not None and ids != reference:
            raise ValueError(f"{path}: token mismatch")
        reference = ids
    for m, mode in enumerate(MODES):
        for tasks in [(t,) for t in TASKS] + [TASKS]:
            # Preserve the pairing. Average both repeats and the selected prompts
            # within each process before estimating the interval between builds.
            a, b = ([statistics.mean(samples[f"{i}{arm}"][t, m, j] for t in tasks for j in (1, 2))
                     for i in range(count)] for arm in "AB")
            delta = [y - x for x, y in zip(a, b)]
            # Prefill produces the first of the 96 output tokens before the decode timer starts.
            print(mode, "+".join(tasks), "tok/s A B", 95 / statistics.mean(a), 95 / statistics.mean(b),
                  "seconds B - A", statistics.mean(delta), "95% t CI", ab.ci_t(delta),
                  "B faster", sum(v < 0 for v in delta), "of", count)


def run(args):
    ab_sampler.require_lock()
    if args.rounds < 2:
        raise ValueError("need at least two rounds")
    if any(k.startswith("MAAVO_CODE_") or k in ("MAAVO_NO_SPEC_KERNELS", "MAAVO_NO_NS_KERNELS") for k in os.environ):
        raise ValueError("unset kernel overrides before running")
    args.directory.mkdir(parents=True)
    reference = None
    manifests = {}

    def observe(stage, child=None):
        load, mem = ab.sysload()
        jobs = ab.competitors(child)
        row = dict(stage=stage, load=load, mem_kb=mem, competing=jobs,
                   uptime=subprocess.check_output(["uptime"], text=True).strip())
        with (args.directory / "observations.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
        if jobs or (stage == "start" and not 0 <= load <= 3):
            raise ValueError("competing jobs or invalid starting load")

    observe("start")
    for i in range(args.rounds):
        for arm in ("BA" if i % 2 else "AB"):
            label = f"{i}{arm}"
            obj = args.baseline if arm == "A" else args.candidate
            subprocess.run(["scripts/bench/m73_wait_vram.sh", "true"], check=True)
            env = dict(os.environ, MAAVO_CODE_decode_window_spec=str(obj.resolve()))
            fingerprint = ab.hashes(args.exe, env)
            if fingerprint != manifests.setdefault(arm, fingerprint):
                raise ValueError(f"{label}: build changed between runs")
            (args.directory / f"{label}.json").write_text(json.dumps(fingerprint))
            path = args.directory / f"{label}.log"
            with path.open("w") as out, subprocess.Popen([args.exe, args.model, args.mtp], env=env,
                                                          stdout=out, stderr=subprocess.STDOUT) as proc:
                while True:
                    try:
                        proc.wait(timeout=1)
                        break
                    except subprocess.TimeoutExpired:
                        observe(label, proc.pid)
            if proc.returncode or fingerprint != ab.hashes(args.exe, env):
                raise ValueError(f"{path}: process failed or build changed")
            if f"module decode_window_spec: code object overridden by {obj.resolve()} (" not in path.read_text():
                raise ValueError(f"{path}: missing module override")
            ids, _ = parse(path)
            if reference is not None and ids != reference:
                raise ValueError(f"{path}: token mismatch")
            reference = ids
            print(label, "matched", flush=True)
    observe("end")
    summarize(args.directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--rounds", default=8, type=int)
    parser.add_argument("directory", type=Path)
    for name in ("exe", "model", "mtp", "baseline", "candidate"):
        parser.add_argument(name, type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.summarize:
            summarize(args.directory)
        elif not all((args.exe, args.model, args.mtp, args.baseline, args.candidate)):
            parser.error("supply directory, exe, model, mtp, baseline and candidate")
        else:
            run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"unavailable: {err}")
