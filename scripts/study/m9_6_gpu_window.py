#!/usr/bin/env python3
"""M9.6: GPU zero-copy rate (m9_6_gpu_stream log) inside a wall-clock window [t0_ms, t1_ms): bytes of the launches that ended inside the window over the time
between the first and the last such launch end. Usage: m9_6_gpu_window.py <gpu log> <t0_ms> <t1_ms>"""
import sys
rows = []
for ln in open(sys.argv[1]):
    if ln.startswith("L "):
        _, t, b, ms = ln.split(); rows.append((float(t), float(b), float(ms)))
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
w = [r for r in rows if t0 <= r[0] < t1]
if len(w) < 3:
    print("gpu: unavailable (fewer than 3 launches in the window)"); sys.exit(0)
span = (w[-1][0] - w[0][0]) / 1e3
b = sum(r[1] for r in w[1:])
kern = sum(r[2] for r in w[1:]) / 1e3
print(f"gpu zero-copy: {b / span / 1e9:.2f} GB/s over {span:.2f} s ({len(w)} launches; kernel-only {b / kern / 1e9:.2f} GB/s)")
