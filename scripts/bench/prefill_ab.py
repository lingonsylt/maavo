#!/usr/bin/env python3
"""Paired A/B of the batched prefill of two builds.

  scripts/timing_run.sh scripts/bench/prefill_ab.py A B [--lengths 8192,36864] [--behind P] [--runs 2] [--blocks 1] [-- more options of maavo-run]

A and B are the maavo-run programs of two builds. They run one after the other, A B B A per block, with the server's settings for a card with monitors. --behind P: the prompts follow a prefix of P
tokens, like the next turn of a conversation. Neighbours are a pair, and the difference of a pair is that of the medians of its runs. The 95% interval is Student's t over the pairs: with the two
pairs of one block it is wide.
"""
import argparse
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

from compare_replay import t_interval

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots"
RUN = re.compile(r"run \d+: (\d+) tokens at \d+, ([\d.]+) ms, next token (-?\d+)")


def vram_used_mib():
    cards = [c / "device" for c in Path("/sys/class/drm").glob("card[0-9]*") if (c / "device/mem_info_vram_total").exists()]
    card = max(cards, key=lambda c: int((c / "mem_info_vram_total").read_text()))   # the processor's graphics is a card, too
    return int((card / "mem_info_vram_used").read_text()) >> 20


def wait_for_card():
    for _ in range(60):   # the process before may still hold memory
        if not any(Path("/sys/class/kfd/kfd/proc").iterdir()):
            return
        time.sleep(1)
    sys.exit("another program uses the graphics card")


def run(program, a, out):
    wait_for_card()
    command = [program, "--model", a.model, "--prefill", "batched", "--prefill-bench", a.lengths, "--runs", str(a.runs), "--bench-text", a.text, "--experts", "cache", "--exec", "window",
               "--wgs", "52", "--ctx", "131344", "--kv-int8", "1", "--cache-reserve", str(max(5120, vram_used_mib() + 3072)), "--cache-profile", "config/expert_profile_iq4xs.bin"]
    if a.behind:
        command += ["--prefill-incr", str(a.behind), "--incr-state", str(a.out / f"behind_{a.behind}.state")]
    with out.open("w") as log:
        if subprocess.run(command + a.more, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode:
            sys.exit(f"{program} failed, see {out}")
    result = {}
    for tokens, ms, following in RUN.findall(out.read_text()):
        result.setdefault(int(tokens), []).append((float(ms), int(following)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--lengths", default="8192,36864")
    p.add_argument("--behind", type=int, default=0)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--model")
    p.add_argument("--text", default="bench/corpus/parity_all.txt")
    p.add_argument("--out", type=Path, default=ROOT / "bench/results/prefill_ab")
    p.add_argument("more", nargs="*")
    a = p.parse_args()
    a.model = a.model or str(next(MODELS.glob("*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")))
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    order = "ABBA" * a.blocks
    arms = [run(str(Path(a.a if arm == "A" else a.b).resolve()), a, a.out / f"{i}_{arm}.log") for i, arm in enumerate(order)]
    where = f"behind {a.behind} tokens" if a.behind else "from an empty sequence"
    for tokens in arms[0]:
        median = [statistics.median(ms for ms, _ in arm[tokens]) for arm in arms]
        of = {arm: statistics.median(m for m, o in zip(median, order) if o == arm) for arm in "AB"}
        change = [100 * (median[i + (order[i] == "A")] / median[i + (order[i] == "B")] - 1) for i in range(0, len(order), 2)]
        low, high = t_interval(change)
        print(f"{tokens} tokens {where}: A {of['A']:.1f} ms, {1000 * tokens / of['A']:.1f} tokens/s; B {of['B']:.1f} ms, {1000 * tokens / of['B']:.1f} tokens/s; "
              f"B against A {statistics.mean(change):+.2f}% [{low:+.2f}, {high:+.2f}], pairs {' '.join(f'{c:+.2f}' for c in change)}")
        if len({following for arm in arms for _, following in arm[tokens]}) > 1:
            print("  the greedy next token is not the same in all runs")


if __name__ == "__main__":
    main()
