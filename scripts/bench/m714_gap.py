#!/usr/bin/env python3
"""M7.14: GPU idle time per decode round from a rocprofv3 kernel + HIP runtime trace (scripts/bench/m714_gap.sh).

usage: m714_gap.py <trace dir holding gap_kernel_trace.csv, gap_hip_api_trace.csv, gap_memory_copy_trace.csv> [--rounds-csv FILE]

Decode segments are maximal runs of decode_* kernels (decode_window_*, decode_mtp) that no prefill (pf_*) kernel on any queue interrupts and that have no gap above 50 ms.
Each segment is then split where the window kind changes: "spec" (a decode_mtp draft follows the window), "plain" (N = 1, no draft),
"fill" (N >= 2 without a draft: the short prompt fed through windows). One round = from the start of a decode_window_* dispatch to the start of the next
decode_window_* dispatch of the same segment (the MTP draft that follows the verify window belongs to the round of that window).
Per round:
  wall      = start(next window) - start(this window)
  gpu busy  = union of all kernel intervals on the decode queue inside the round, plus the device copies (memory-copy trace)
  idle      = wall - gpu busy: time the decode queue has nothing executing
  host      = HIP runtime calls of the decode thread that overlap the idle intervals (time inside them, by function), and the rest of the idle
              time that no HIP call covers (host code between calls: sampling, acceptance, cache bookkeeping)
Kernels of the cache thread (other queues) are reported separately: they run concurrently and are not counted as decode busy time.
"""
import csv, collections, statistics, sys, os, argparse


def load(d):
    K = list(csv.DictReader(open(os.path.join(d, "gap_kernel_trace.csv"))))
    A = list(csv.DictReader(open(os.path.join(d, "gap_hip_api_trace.csv"))))
    p = os.path.join(d, "gap_memory_copy_trace.csv")
    M = list(csv.DictReader(open(p))) if os.path.exists(p) else []
    for r in K + A + M:
        r["s"], r["e"] = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
    K.sort(key=lambda r: r["s"])
    A.sort(key=lambda r: r["s"])
    M.sort(key=lambda r: r["s"])
    return K, A, M


def union(iv, lo, hi):
    tot, cur_s, cur_e = 0, None, None
    out = []
    for s, e in sorted((max(s, lo), min(e, hi)) for s, e in iv if e > lo and s < hi):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                out.append((cur_s, cur_e))
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        out.append((cur_s, cur_e))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--rounds-csv", default=None)
    a = ap.parse_args()
    K, A, M = load(a.dir)
    dec = [r for r in K if r["Kernel_Name"].startswith("decode_")]
    q = collections.Counter(r["Queue_Id"] for r in dec).most_common(1)[0][0]
    tid = collections.Counter(r["Thread_Id"] for r in dec).most_common(1)[0][0]
    qk = [r for r in K if r["Queue_Id"] == q]
    # segments: split the decode kernel stream where a prefill kernel (pf_*, any queue) starts between two decode kernels, or at a gap > 50 ms
    pf_starts = [r["s"] for r in K if r["Kernel_Name"].startswith("pf_")]
    import bisect
    segs, cur = [], []
    for r in dec:
        if cur:
            j = bisect.bisect_right(pf_starts, cur[-1]["e"])
            if (j < len(pf_starts) and pf_starts[j] < r["s"]) or r["s"] - cur[-1]["e"] > 50_000_000:
                segs.append(cur)
                cur = []
        cur.append(r)
    if cur:
        segs.append(cur)
    # refine: tag each window "spec" (a decode_mtp follows before the next window), "fill" (N >= 2 without a draft: the prompt is fed by windows)
    # or "plain" (N = 1 without a draft); split a segment where the tag changes
    def tag(sg, i):
        r = sg[i]
        nxt = next((x for x in sg[i + 1:] if x["Kernel_Name"].startswith("decode_window")), None)
        if any(x["Kernel_Name"] == "decode_mtp" and r["s"] < x["s"] and (nxt is None or x["s"] < nxt["s"]) for x in sg[i + 1:i + 4]):
            return "spec"
        return "plain" if r["Kernel_Name"].endswith("1") else "fill"
    fine = []
    for sg in segs:
        cur, ct = [], None
        for i, r in enumerate(sg):
            if r["Kernel_Name"].startswith("decode_window"):
                t = tag(sg, i)
                if cur and t != ct:
                    fine.append((ct, cur))
                    cur = []
                ct = t
            cur.append(r)
        if cur:
            fine.append((ct, cur))
    segs = fine
    busy_iv = [(r["s"], r["e"]) for r in qk] + [(m["s"], m["e"]) for m in M]
    other = [r for r in K if r["Queue_Id"] != q]
    api = [r for r in A if r["Thread_Id"] == tid]
    rows = []
    print(f"decode queue {q}, decode thread {tid}; {len(segs)} decode segments")
    for si, (stag, sg) in enumerate(segs):
        spec = stag == "spec"
        wins = [r for r in sg if r["Kernel_Name"].startswith("decode_window")]
        kinds = collections.Counter(r["Kernel_Name"] for r in sg)
        print(f"\nsegment {si}: {stag}, {len(sg)} kernels ({', '.join(f'{k} x{v}' for k, v in sorted(kinds.items()))}), "
              f"{(sg[-1]['e'] - sg[0]['s']) / 1e6:.1f} ms")
        if len(wins) < 3:
            continue
        per = collections.defaultdict(list)
        host_fn = collections.Counter()
        host_n = collections.Counter()
        tot_idle = tot_wall = tot_api = 0
        other_busy = 0
        for i in range(len(wins) - 1):
            lo, hi = wins[i]["s"], wins[i + 1]["s"]
            bu = union(busy_iv, lo, hi)
            busy = sum(e - s for s, e in bu)
            wall = hi - lo
            idle_iv, t = [], lo
            for s, e in bu:
                if s > t:
                    idle_iv.append((t, s))
                t = max(t, e)
            if hi > t:
                idle_iv.append((t, hi))
            idle = sum(e - s for s, e in idle_iv)
            # host calls inside idle intervals
            api_in = 0
            for r in api:
                if r["e"] <= lo or r["s"] >= hi:
                    continue
                ov = sum(max(0, min(r["e"], e) - max(r["s"], s)) for s, e in idle_iv)
                if ov:
                    host_fn[r["Function"]] += ov
                    host_n[r["Function"]] += 1
                    api_in += ov
            win_k = wins[i]["Kernel_Name"]
            mtp = [r for r in sg if r["Kernel_Name"] == "decode_mtp" and lo <= r["s"] < hi]
            win_ms = (wins[i]["e"] - wins[i]["s"]) / 1e3
            mtp_us = sum(r["e"] - r["s"] for r in mtp) / 1e3
            ob = sum(e - s for s, e in union([(r["s"], r["e"]) for r in other], lo, hi))
            other_busy += ob
            per[win_k].append((wall / 1e3, busy / 1e3, idle / 1e3, win_ms, mtp_us, len(mtp)))
            rows.append({"segment": si, "kind": stag, "round": i, "window": win_k, "wall_us": wall / 1e3, "busy_us": busy / 1e3, "idle_us": idle / 1e3,
                         "window_us": win_ms, "mtp_us": mtp_us, "n_mtp": len(mtp), "idle_api_us": api_in / 1e3, "cache_queue_busy_us": ob / 1e3})
            tot_idle += idle
            tot_wall += wall
            tot_api += api_in
        n = len(wins) - 1
        print(f"  {n} rounds: wall {tot_wall / 1e3:.0f} us, decode-queue idle {tot_idle / 1e3:.0f} us ({100 * tot_idle / tot_wall:.1f}%), "
              f"idle per round mean {tot_idle / 1e3 / n:.1f} us; cache queue busy {other_busy / 1e3:.0f} us during these rounds")
        print(f"  {'window':<20} {'rounds':>6} {'wall us':>9} {'busy us':>9} {'idle us':>9} {'idle p10':>9} {'idle p90':>9} {'window us':>10} {'mtp us':>8}")
        for k in sorted(per):
            v = per[k]
            idl = sorted(x[2] for x in v)
            print(f"  {k:<20} {len(v):>6} {statistics.median(x[0] for x in v):9.1f} {statistics.median(x[1] for x in v):9.1f} {statistics.median(idl):9.1f} "
                  f"{idl[len(idl) // 10]:9.1f} {idl[(9 * len(idl)) // 10]:9.1f} {statistics.median(x[3] for x in v):10.1f} {statistics.median(x[4] for x in v):8.1f}  (medians)")
        print(f"  host in the idle time: HIP calls {tot_api / 1e3:.0f} us ({100 * tot_api / max(tot_idle, 1):.1f}% of idle), the rest ({(tot_idle - tot_api) / 1e3:.0f} us) is host code between calls")
        for f, t in host_fn.most_common(8):
            print(f"    {f:<34} {t / 1e3:9.1f} us total, {host_n[f]:5d} calls, {t / 1e3 / n:7.2f} us per round")
    if a.rounds_csv and rows:
        with open(a.rounds_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
