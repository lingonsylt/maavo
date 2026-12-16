#!/usr/bin/env python3
"""M7.14: summarise a rocprofv3 thread-trace stats CSV (stats_ui_output_agent_*_dispatch_*.csv; per instruction: Hitcount, Latency, Stall, Idle in cycles).
usage: m714_att_stats.py <stats.csv> [--top 25] [--lo VADDR --hi VADDR]
Prints: cycles per instruction class (sum of Latency = cycles from issue to the next instruction of the wave, so waits land on the s_waitcnt that waits),
s_waitcnt split by the counter it waits on (vmcnt = vector memory, lgkmcnt = LDS/SMEM/GDS, vscnt = stores), and the hottest instructions.
The trace covers the waves of one SIMD of one WGP (rocprofv3 --att-target-cu / --att-simd-select)."""
import argparse, csv, collections, re
ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--top", type=int, default=25)
ap.add_argument("--lo", type=int, default=None)
ap.add_argument("--hi", type=int, default=None)
ap.add_argument("--elf", default=None, help="unbundled code object with line tables (same instructions as the traced one): cycles per source function / line")
a = ap.parse_args()


def klass(ins):
    op = ins.split()[0] if ins.split() else ""
    if op.startswith(";"): return None
    if op == "s_waitcnt" or op.startswith("s_waitcnt_"):
        k = []
        if "vmcnt" in ins and "vmcnt(63)" not in ins: k.append("vm")
        if "lgkmcnt" in ins and "lgkmcnt(63)" not in ins: k.append("lgkm")
        if op == "s_waitcnt_vscnt" or "vscnt" in ins: k.append("vs")
        if op == "s_waitcnt_depctr": return "s_waitcnt_depctr"
        return "waitcnt " + "+".join(k) if k else "waitcnt other"
    if op in ("s_barrier",): return "s_barrier (workgroup)"
    if op.startswith("s_sleep"): return "s_sleep"
    if op.startswith("s_load") or op.startswith("s_buffer_load") or op.startswith("s_store") or op.startswith("s_atomic") or op.startswith("s_dcache") or op.startswith("s_gl1") : return "SMEM"
    if op.startswith("scratch_load"): return "scratch load"
    if op.startswith("scratch_store"): return "scratch store"
    if op.startswith("global_load") or op.startswith("buffer_load") or op.startswith("flat_load"): return "VMEM load"
    if op.startswith("global_store") or op.startswith("buffer_store") or op.startswith("flat_store"): return "VMEM store"
    if op.startswith("global_atomic") or op.startswith("buffer_atomic") or op.startswith("flat_atomic"): return "VMEM atomic"
    if op.startswith("buffer_gl") : return "cache invalidate"
    if op.startswith("ds_"): return "LDS"
    if op.startswith("v_dot") : return "VALU dot"
    if op.startswith("v_"): return "VALU other"
    if op.startswith("s_cbranch") or op.startswith("s_branch") or op.startswith("s_setpc") or op.startswith("s_getpc") or op.startswith("s_swappc"): return "branch"
    if op.startswith("s_delay_alu") or op.startswith("s_clause") or op == "s_nop" or op.startswith("s_set_inst_prefetch"): return "hint/nop"
    if op.startswith("s_"): return "SALU"
    return "other:" + op


rows = []
for r in csv.DictReader(open(a.csv)):
    v = int(r["Vaddr"])
    if a.lo is not None and v < a.lo: continue
    if a.hi is not None and v >= a.hi: continue
    k = klass(r["Instruction"])
    if k is None: continue
    rows.append((k, v, r["Instruction"], int(r["Hitcount"]), int(r["Latency"]), int(r["Stall"]), int(r["Idle"])))
tot_lat = sum(x[4] for x in rows)
tot_hit = sum(x[3] for x in rows)
agg = collections.defaultdict(lambda: [0, 0, 0, 0])
for k, v, ins, h, l, s, i in rows:
    g = agg[k]; g[0] += h; g[1] += l; g[2] += s; g[3] += i
print(f"instructions executed (hitcount sum) {tot_hit}, cycles (latency sum) {tot_lat}, cycles per instruction {tot_lat / max(tot_hit, 1):.2f}")
print(f"{'class':<26} {'issued':>10} {'cycles':>12} {'%cyc':>6} {'stall':>11} {'idle':>11} {'cyc/inst':>9}")
for k, g in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    print(f"{k:<26} {g[0]:>10} {g[1]:>12} {100 * g[1] / max(tot_lat, 1):6.1f} {g[2]:>11} {g[3]:>11} {g[1] / max(g[0], 1):9.1f}")
print(f"\ntop {a.top} instructions by cycles:")
for k, v, ins, h, l, s, i in sorted(rows, key=lambda x: -x[4])[:a.top]:
    print(f"  {v:>8} {100 * l / max(tot_lat, 1):5.1f}% hits {h:>7} cyc {l:>10} stall {s:>9}  {ins[:90]}")

if a.elf:
    import subprocess, os
    a2l = os.path.expanduser("~/.local/opt/rocm-sdk-7.13/lib/llvm/bin/llvm-addr2line")
    hot = [x for x in rows if x[4] > 0]
    out = subprocess.run([a2l, "-e", a.elf, "-f", "-i", "-C"], input="\n".join(hex(x[1]) for x in hot) + "\n", capture_output=True, text=True).stdout.split("\n")
    # llvm-addr2line prints frames (function, file:line) pairs per address and an empty line between addresses only with --output-style; split by re-running per address is slow,
    # so use the address echo: rerun with -a (prints the address before its frames)
    out = subprocess.run([a2l, "-e", a.elf, "-f", "-i", "-C", "-a"], input="\n".join(hex(x[1]) for x in hot) + "\n", capture_output=True, text=True).stdout.split("\n")
    frames = {}
    cur = None
    i = 0
    while i < len(out):
        ln = out[i]
        if ln.startswith("0x"):
            cur = int(ln, 16); frames[cur] = []; i += 1; continue
        if cur is not None and i + 1 < len(out) and ln:
            frames[cur].append((ln, out[i + 1].split("/")[-1])); i += 2; continue
        i += 1
    KEY = ["gemv_wg2", "gemv_pipe_d", "gemv_pipe", "gsync_new", "gsync_old", "stage_x", "build_union", "gdn_head_win", "gdn_head", "a2_phase", "a0_unit_split", "a0_unit", "moe_gu_run", "moe_dn_run",
           "tile_f32", "tile_bf16", "quant_wave", "put_q", "moe_top8", "run_jobs", "pb_kernel"]
    def region(fr):
        for f, loc in fr:   # innermost first
            for k in KEY:
                if f.startswith(k + "<") or f.startswith(k + "(") or f == k:
                    return k, loc
        return (fr[0][0][:40], fr[0][1]) if fr else ("?", "?")
    byreg = collections.defaultdict(lambda: [0, 0]); byline = collections.defaultdict(lambda: [0, 0, ""])
    for k, v, ins, h, l, st, idl in hot:
        fr = frames.get(v, [])
        r, loc = region(fr)
        byreg[r][0] += l; byreg[r][1] += h
        inner = fr[0][1] if fr else "?"
        bl = byline[(r, inner, k)]; bl[0] += l; bl[1] += h
    print("\ncycles by code region (innermost frame among the known kernel functions):")
    for r, (l, h) in sorted(byreg.items(), key=lambda kv: -kv[1][0]):
        print(f"  {r:<16} {100 * l / max(tot_lat, 1):5.1f}%  cycles {l:>11}  instructions {h:>9}")
    print("\ntop source lines (region, innermost file:line, instruction class):")
    for (r, inner, k), (l, h, _) in sorted(byline.items(), key=lambda kv: -kv[1][0])[:a.top]:
        print(f"  {100 * l / max(tot_lat, 1):5.1f}%  {r:<14} {inner:<28} {k:<16} cycles {l:>10} hits {h:>8}")
    # compact summary without the phase_bench harness (region pb_kernel: layer pick, timing, next-repetition ids; outside the timed phase work)
    keep = [(k, l, frames.get(v, [])) for k, v, ins, h, l, st, idl in hot if region(frames.get(v, []))[0] != "pb_kernel"]
    tk = sum(x[1] for x in keep)
    def share(pred):
        return 100 * sum(l for k, l, fr in keep if pred(k, fr)) / max(tk, 1)
    in_gsync = lambda fr: region(fr)[0] == "gsync_new"
    print(f"\nwithout the harness (pb_kernel region, {100 * (tot_lat - tk) / max(tot_lat, 1):.1f}% of cycles): "
          f"grid barrier (gsync_new) {share(lambda k, fr: in_gsync(fr)):.1f}% | "
          f"vm wait {share(lambda k, fr: not in_gsync(fr) and 'vm' in k and k.startswith('waitcnt')):.1f}% | "
          f"lgkm wait {share(lambda k, fr: not in_gsync(fr) and k == 'waitcnt lgkm'):.1f}% | "
          f"WG s_barrier {share(lambda k, fr: not in_gsync(fr) and k.startswith('s_barrier')):.1f}% | "
          f"VALU {share(lambda k, fr: k.startswith('VALU')):.1f}% | "
          f"scratch {share(lambda k, fr: k.startswith('scratch')):.1f}% | "
          f"other {share(lambda k, fr: not in_gsync(fr) and not k.startswith(('waitcnt', 's_barrier', 'VALU', 'scratch'))):.1f}%")
