#!/usr/bin/env python3
"""M7.11: which byte ranges of the big file mappings of a process are resident (pagemap present bit; no root needed).
   scripts/bench/m711_pagemap.py <pid> [min_mapping_MiB=1000]   prints, per mapping, the resident ranges (file offset, MiB) merged over gaps of < 1 MiB."""
import os, re, struct, sys
pid = int(sys.argv[1]); minmib = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
page = os.sysconf('SC_PAGE_SIZE')
pm = open(f'/proc/{pid}/pagemap', 'rb')
for line in open(f'/proc/{pid}/maps'):
    m = re.match(r'([0-9a-f]+)-([0-9a-f]+)\s+\S+\s+([0-9a-f]+)\s+\S+\s+\d+\s*(.*)', line)
    a, b, off, path = int(m.group(1), 16), int(m.group(2), 16), int(m.group(3), 16), m.group(4)
    if not path.startswith('/') or (b - a) < minmib * 1048576:
        continue
    n = (b - a) // page
    pm.seek(a // page * 8)
    raw = pm.read(n * 8)
    pres = [(struct.unpack_from('<Q', raw, i * 8)[0] >> 63) & 1 for i in range(n)]
    runs, start, gap = [], None, 0
    for i, p in enumerate(pres):
        if p:
            if start is None: start = i
            last = i; gap = 0
        elif start is not None:
            gap += 1
            if gap * page >= 1048576:
                runs.append((start, last)); start = None
    if start is not None: runs.append((start, last))
    tot = sum(pres) * page / 1048576
    print(f'{os.path.basename(path)[-12:]} mapping {(b - a) / 1048576:.0f} MiB, resident {tot:.0f} MiB')
    for s, e in runs:
        print(f'   file offset {(off + s * page) / 1048576:10.1f} .. {(off + (e + 1) * page) / 1048576:10.1f} MiB  ({(e - s + 1) * page / 1048576:.0f} MiB span)')
