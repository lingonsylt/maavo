#!/usr/bin/env python3
"""Bytes read per decoded token for a maavo-inspect tensor listing (method of docs/spec/qwen4exp_bytes_per_token.md).

usage: m3_2_roofline.py <maavo-inspect output file> [--depth D] [--bw GBps]
Nothing is measured here: the bytes are derived from the tensor sizes in the listing. The bandwidth is an input
(default 616 GB/s, the figure measured by doctor in M0.1).
"""
import re, sys

def main():
    path = sys.argv[1]
    depth, bw = 100, 616.0
    a = sys.argv[2:]
    while a:
        if a[0] == '--depth': depth = int(a[1])
        elif a[0] == '--bw': bw = float(a[1])
        a = a[2:]
    rows = []
    pat = re.compile(r'^(\S+)\s+(\S+)\s+\[([0-9,]+)\]\s+(\d+)\s+(\d+)\s+(\d+)\s*$')
    for line in open(path):
        m = pat.match(line)
        if m: rows.append((m.group(1), m.group(2), [int(x) for x in m.group(3).split(',')], int(m.group(4))))
    dense = experts = 0
    classes = {}
    n_exp_tensors = 0
    for name, ty, shape, nbytes in rows:
        if name.startswith('blk.40.'): continue                 # MTP block, not evaluated
        if name in ('token_embd.weight', 'per_layer_token_embd.weight'): continue
        if '_exps.' in name:
            experts += nbytes * 8 // 256
            n_exp_tensors += 1
            continue
        dense += nbytes
        cls = re.sub(r'^blk\.\d+\.', '', name)
        classes[(cls, ty)] = classes.get((cls, ty), 0) + nbytes
    token_row = 2048 // 32 * 18        # IQ4_NL token_embd row
    engram = 16 * (128 // 32) * 18     # 16 IQ4_NL rows of 128
    state_read = 30 * 2097152 + 30 * 98304 + 9 * 8192 * 4
    pools = (depth + 1) // 4
    sel = min(pools, 512) * 4 + (depth + 1) % 4
    kv = 10 * (pools * 256 + sel * 2048)
    weights = dense + experts + token_row + engram
    total = weights + state_read + kv
    print(f'listing: {path}  ({len(rows)} tensors, {n_exp_tensors} expert tensors in blocks 0..39)')
    print(f'trunk dense weights (blocks 0..39 non-expert + output + output_hc): {dense:>15,} B')
    print(f'routed experts, 8 of 256 per layer, 40 layers:                       {experts:>15,} B')
    print(f'token_embd row + engram rows:                                        {token_row + engram:>15,} B')
    print(f'weights + lookups:                                                   {weights:>15,} B')
    print(f'recurrent state read (S, conv, PLE history; the same amount is written): {state_read:>10,} B')
    print(f'QSA KV + indexer at depth {depth}:                                      {kv:>15,} B')
    print(f'TOTAL read per token:                                                {total:>15,} B = {total/2**30:.4f} GiB')
    t = total / (bw * 1e9)
    print(f'at {bw:.0f} GB/s: {t*1e3:.4f} ms per token = {1.0/t:.2f} tok/s (ceiling; reads only, state writes {state_read:,} B not counted)')
    print('dense by tensor class:')
    for (cls, ty), b in sorted(classes.items(), key=lambda kv: -kv[1])[:14]:
        print(f'  {b:>14,} B  {cls} [{ty}]')

main()
