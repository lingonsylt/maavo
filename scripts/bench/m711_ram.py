#!/usr/bin/env python3
"""M7.11: host RAM breakdown of one engine process (Linux only; offline tooling).

  scripts/bench/m711_ram.py <out_prefix> [--interval S] -- <command...>

Runs <command> (typically `scripts/gpu_run.sh build_m711/maavo-long ...`), finds the engine process (the first descendant whose exe name starts with
"maavo-"), and every <interval> seconds records:
  - /proc/meminfo: MemAvailable, Cached, Shmem, AnonPages, Mapped, SwapTotal-SwapFree
  - the amdgpu GTT and VRAM use from sysfs (mem_info_gtt_used, mem_info_vram_used of the card with the largest VRAM)
  - /proc/<pid>/status: VmRSS, RssAnon, RssFile, RssShmem, VmSwap, VmLck, VmPin
  - /proc/<pid>/smaps classified into categories (resident kB, swapped kB, virtual kB per category):
      model_file   file mapping of a .gguf (resident = mapped GGUF pages of the process; HF-cache shards have blob names, so they appear as f_<name> rows below)
      f_<name>     any other file mapping of at least 100 MiB (the GGUF shards)
      kfd_dri      mapping of /dev/kfd or /dev/dri/* (pinned host memory and GPU buffers that are mapped into the process)
      heap         [heap]
      anon_big     anonymous mapping of >= 64 MiB (virtual size)
      anon_small   other anonymous mappings (thread stacks, malloc arenas)
      lib          other file mappings (libraries, the binary, code objects)
      shmem_other  /dev/shm, memfd, SYSV
  - fincore-like: cached pages of every .gguf the process has mapped, from /proc/<pid>/map_files is not readable, so `fincore` (util-linux) is used when it exists.
Writes <out_prefix>.tsv (one row per sample), <out_prefix>.out (the command's output, each line prefixed with seconds since start) and prints the peak of every column.
"""
import os
import re
import subprocess
import sys
import threading
import time


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def meminfo():
    d = {}
    for line in read("/proc/meminfo").splitlines():
        m = re.match(r"(\w+):\s+(\d+) kB", line)
        if m:
            d[m.group(1)] = int(m.group(2))
    return d


def gpu_card():
    best, bv = None, 0
    for c in sorted(os.listdir("/sys/class/drm")):
        if not re.fullmatch(r"card\d+", c):
            continue
        p = f"/sys/class/drm/{c}/device/mem_info_vram_total"
        try:
            v = int(read(p))
        except ValueError:
            continue
        if v > bv:
            best, bv = f"/sys/class/drm/{c}/device", v
    return best


def descendants(pid):
    out = []
    try:
        kids = read(f"/proc/{pid}/task/{pid}/children").split()
    except OSError:
        kids = []
    for k in kids:
        out.append(int(k))
        out += descendants(int(k))
    return out


def find_engine(root):
    for p in [root] + descendants(root):
        try:
            exe = os.path.basename(os.readlink(f"/proc/{p}/exe"))
        except OSError:
            continue
        if exe.startswith("maavo-") or exe == "maavo_gpu_tests":
            return p
    return None


def smaps_classes(pid):
    cats = {}
    cur = None
    big = 64 * 1024  # kB
    hdr = re.compile(r"^([0-9a-f]+)-([0-9a-f]+)\s+(\S+)\s+\S+\s+\S+\s+\S+\s*(.*)$")
    for line in read(f"/proc/{pid}/smaps").splitlines():
        m = hdr.match(line)
        if m:
            a, b, perm, path = int(m.group(1), 16), int(m.group(2), 16), m.group(3), m.group(4).strip()
            size = (b - a) // 1024
            if path.endswith(".gguf"):
                cat = "model_file"
            elif path.startswith("/dev/kfd") or path.startswith("/dev/dri"):
                cat = "kfd_dri"
            elif path.startswith("/dev/shm") or path.startswith("/memfd") or "SYSV" in path or path.startswith("/dev/zero"):
                cat = "shmem_other"
            elif path == "[heap]":
                cat = "heap"
            elif path.startswith("/"):
                cat = "file:" + path   # split below: files of at least 100 MiB (the GGUF shards, whatever their name) keep their own row, the rest is "lib"
            elif path.startswith("["):
                cat = "anon_small"
            else:
                cat = "anon_big" if size >= big else "anon_small"
            cur = cats.setdefault(cat, {"virt": 0, "rss": 0, "swap": 0, "n": 0})
            cur["virt"] += size
            cur["n"] += 1
            continue
        if cur is None:
            continue
        k = line.split(":")[0]
        if k == "Rss":
            cur["rss"] += int(line.split()[1])
        elif k == "Swap":
            cur["swap"] += int(line.split()[1])
    merged = {}
    for cat, v in cats.items():
        if cat.startswith("file:"):
            key = "f_" + os.path.basename(cat[5:])[-12:] if v["virt"] >= 100 * 1024 else "lib"
        else:
            key = cat
        m = merged.setdefault(key, {"virt": 0, "rss": 0, "swap": 0, "n": 0})
        for k in m:
            m[k] += v[k]
    return merged


def status(pid):
    d = {}
    for line in read(f"/proc/{pid}/status").splitlines():
        m = re.match(r"(Vm\w+|Rss\w+):\s+(\d+) kB", line)
        if m:
            d[m.group(1)] = int(m.group(2))
    return d


def main():
    if "--" not in sys.argv:
        print(__doc__)
        return 2
    i = sys.argv.index("--")
    args, cmd = sys.argv[1:i], sys.argv[i + 1:]
    prefix = args[0]
    interval = 2.0
    if "--interval" in args:
        interval = float(args[args.index("--interval") + 1])
    card = gpu_card()
    t0 = time.time()
    out = open(prefix + ".out", "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in proc.stdout:
            out.write(f"[{time.time() - t0:8.1f}] {line}")
            out.flush()

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    cols = None
    rows = []
    eng = None
    while proc.poll() is None:
        if eng is None:
            eng = find_engine(proc.pid)
        mi = meminfo()
        r = {"t": round(time.time() - t0, 1), "MemAvailable": mi.get("MemAvailable", 0), "Cached": mi.get("Cached", 0), "Shmem": mi.get("Shmem", 0),
             "MemFree": mi.get("MemFree", 0), "AnonPages": mi.get("AnonPages", 0), "Mapped": mi.get("Mapped", 0), "SwapUsed": mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)}
        if card:
            for name, f in (("gtt_used", "mem_info_gtt_used"), ("vram_used", "mem_info_vram_used")):
                try:
                    r[name] = int(read(f"{card}/{f}")) // 1024
                except ValueError:
                    r[name] = 0
        if eng is not None:
            st = status(eng)
            for k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap", "VmLck", "VmPin"):
                r[k] = st.get(k, 0)
            for cat, v in smaps_classes(eng).items():
                r[cat + "_rss"] = v["rss"]
                r[cat + "_swap"] = v["swap"]
                r[cat + "_virt"] = v["virt"]
        rows.append(r)
        time.sleep(interval)
    th.join(timeout=5)
    out.close()
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(prefix + ".tsv", "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(k, 0)) for k in keys) + "\n")
    print(f"exit {proc.returncode}, {len(rows)} samples, engine pid {eng}")
    for k in keys:
        if k == "t":
            continue
        vals = [r.get(k, 0) for r in rows]
        # MemAvailable: report the minimum, everything else the maximum
        v = min(vals) if k == "MemAvailable" else max(vals)
        print(f"  {'min' if k == 'MemAvailable' else 'max'} {k:22s} {v / 1024:10.1f} MiB")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
