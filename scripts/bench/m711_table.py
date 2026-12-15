#!/usr/bin/env python3
"""M7.11: prints the sampler TSV of scripts/bench/m711_ram.py as a MiB table (every <step>th sample) and the steady values after open.
   scripts/bench/m711_table.py <prefix.tsv> [step]"""
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter='\t'))
step = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cols = ['t', 'MemAvailable', 'MemFree', 'Cached', 'Shmem', 'SwapUsed', 'gtt_used', 'vram_used', 'VmRSS', 'RssAnon', 'RssFile', 'RssShmem', 'VmSwap']
extra = sorted({k[:-4] for r in rows for k in r if k.endswith('_rss') and k not in ('VmRSS',)})
cols += [e + '_rss' for e in extra]
print('\t'.join(c.replace('_rss', '') if c.endswith('_rss') else c for c in cols))
for r in rows[::step]:
    print('\t'.join(r['t'] if c == 't' else str(int(float(r.get(c, 0) or 0)) // 1024) for c in cols))
