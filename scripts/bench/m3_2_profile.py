#!/usr/bin/env python3
"""Per-op GPU time breakdown of one decode token from a rocprofv3 kernel trace of maavo-run (--exec=ops).
usage: python3 -I m3_2_profile.py base_kernel_trace.csv [skip_tokens]
Segments the trace into tokens (40 moe_finish launches each), labels every launch by replaying the layer order of
engine.cpp, and prints mean per-token kernel time per label plus the gaps (token span minus kernel time)."""
import csv, sys, collections, statistics
path = sys.argv[1]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 45
rows = []
for r in csv.DictReader(open(path)):
    if r['Kernel_Name'].startswith('__amd_rocclr'):
        continue
    rows.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), r['Kernel_Name']))
rows.sort()
toks, cur, nfin = [], [], 0
for k in rows:
    cur.append(k)
    if k[2] == 'moe_finish':
        nfin += 1
        if nfin % 40 == 0:
            toks.append(cur); cur = []
tail = cur          # head + argmax of the last token if any are pending
# the head (hc_mix, quantize, output gemv, argmax) follows the 40th moe_finish: attach the following launches until the next token start
# (only the tokens that were evaluated with logits have it); handled by label rules below.
def label(seq, with_head):
    out = []
    i = 0
    n = len(seq)
    layer = 0
    def nm(j): return seq[j][2] if j < n else ''
    while i < n:
        k = nm(i)
        out.append(None)
        i += 1
    return out
# simple state machine over names
def classify(seq):
    labs = []
    il = 0
    st = 'start'
    hcseen = 0
    gdn_or_qsa = None
    mix_idx = 0
    j = 0
    n = len(seq)
    names = [s[2] for s in seq]
    while j < n:
        k = names[j]
        labs.append(k)
        j += 1
    return names
def label_token(names):
    L = []
    i = 0
    n = len(names)
    def take(count, lab):
        nonlocal i
        for _ in range(count):
            L.append(lab); i += 1
    for il in range(40):
        if i < n and names[i] == 'engram_dequant':
            L.append('ple: engram_dequant'); i += 1
            L.append('ple: key gemv (bf16)'); i += 1
            L.append('ple: value gemv (bf16)'); i += 1
            L.append('ple: inject'); i += 1
        for half in ('attn', 'ffn'):
            # hc_mix
            def hc():
                nonlocal i
                L.append('hc: rmsnorm'); i += 1
                L.append('hc: quantize'); i += 1
                L.append('hc: down gemv (q8_0 260x8192)'); i += 1
                L.append('hc: hc_lo'); i += 1
                L.append('hc: quantize lo'); i += 1
                L.append('hc: up gemv (q6_k 8192x256)'); i += 1
                L.append('hc: mix_out'); i += 1
                L.append('quantize a'); i += 1
            hc()
            if half == 'attn':
                if names[i].startswith('gemv_') and names[i + 2] == 'gdn_conv':
                    L.append('gdn: qkvz gemv'); i += 1
                    L.append('gdn: beta_alpha gemv'); i += 1
                    L.append('gdn: conv'); i += 1
                    L.append('gdn: step'); i += 1
                    L.append('gdn: quantize og'); i += 1
                    L.append('gdn: ssm_out gemv'); i += 1
                else:
                    for lb in ('qsa: q gemv', 'qsa: k gemv', 'qsa: v gemv', 'qsa: idx_k gemv (bf16)', 'qsa: idx_q gemv (bf16)'):
                        L.append(lb); i += 1
                    L.append('qsa: prep'); i += 1
                    if names[i] == 'qsa_pool': L.append('qsa: pool'); i += 1
                    if names[i] == 'qsa_score': L.append('qsa: score'); i += 1
                    L.append('qsa: topk'); i += 1
                    L.append('qsa: attn'); i += 1
                    L.append('qsa: quantize O'); i += 1
                    L.append('qsa: o gemv'); i += 1
                L.append('hc_combine'); i += 1
            else:
                L.append('moe: router gemv (f32)'); i += 1
                L.append('moe: route top8'); i += 1
                L.append('moe: gate/up+swiglu'); i += 1
                L.append('moe: down'); i += 1
                L.append('moe: combine'); i += 1
                L.append('shexp: gate gemv'); i += 1
                L.append('shexp: up gemv'); i += 1
                L.append('shexp: swiglu'); i += 1
                L.append('shexp: quantize'); i += 1
                L.append('shexp: down gemv'); i += 1
                L.append('moe: finish (+hc residual)'); i += 1
    return L, i
def head_labels(names, i):
    L = []
    if i < len(names) and names[i] == 'rmsnorm_rows':
        for lb in ('head: rmsnorm', 'head: quantize', 'head: hc down gemv', 'head: hc_lo', 'head: quantize lo', 'head: hc up gemv', 'head: mix_out', 'head: quantize a', 'head: output gemv', 'head: argmax'):
            if i < len(names): L.append(lb); i += 1
    return L
# collect per-token labelled durations for decode tokens (those followed by head launches)
# Rebuild the full launch list per token including head: re-segment by gaps between a token's last moe_finish and head
allk = rows
# find indices of every 40th moe_finish
idx = [n for n, k in enumerate(allk) if k[2] == 'moe_finish']
tokens = []
prev_e = 0
for t in range(len(idx) // 40):
    a = prev_e
    b = idx[t * 40 + 39] + 1
    # head launches follow when an argmax_k appears before the next token's first rmsnorm... take up to argmax_k
    e = b
    if t + 1 < len(idx) // 40 or True:
        # head: next 10 launches if first is rmsnorm_rows and the 10th is argmax_k
        if b + 10 <= len(allk) and allk[b + 9][2] == 'argmax_k':
            e = b + 10
    tokens.append(allk[a:e])
    prev_e = e
sel = [t for t in tokens[skip:] if t and t[-1][2] == 'argmax_k']
print('tokens in trace', len(tokens), 'decode tokens analysed', len(sel))
acc = collections.defaultdict(list)
spans, ksum, nlaunch, gaps = [], [], [], []
for t in sel:
    names = [k[2] for k in t]
    labs, i = label_token(names)
    labs += head_labels(names, i)
    if len(labs) != len(t):
        print('label mismatch', len(labs), len(t)); continue
    per = collections.defaultdict(float)
    for lb, k in zip(labs, t):
        per[lb] += (k[1] - k[0])
    for lb, v in per.items():
        acc[lb].append(v)
    spans.append(t[-1][1] - t[0][0]); ksum.append(sum(k[1] - k[0] for k in t)); nlaunch.append(len(t))
tot = 0
print('%-34s %10s' % ('label', 'us/token'))
agg = collections.defaultdict(float)
for lb, v in sorted(acc.items(), key=lambda x: -statistics.mean(x[1])):
    m = statistics.mean(v) / 1000
    agg[lb.split(':')[0]] += m
    tot += m
    print('%-34s %10.1f' % (lb, m))
print('--- by group')
for g, v in sorted(agg.items(), key=lambda x: -x[1]):
    print('%-12s %10.1f us' % (g, v))
print('sum of kernel durations %.1f us/token; span first-start to last-end %.1f us; gaps (span - kernels) %.1f us; launches/token %d' % (
    statistics.mean(ksum) / 1000, statistics.mean(spans) / 1000, (statistics.mean(spans) - statistics.mean(ksum)) / 1000, statistics.mean(nlaunch)))
