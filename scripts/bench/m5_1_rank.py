#!/usr/bin/env python3
"""M5.1 token frequency ranking for the reduced-vocabulary draft head.
usage:
  m5_1_rank.py corpus <maavo-tokenize> <model.gguf> <out.i32> [skip=2100]
      frequency over bench/corpus/*.txt (not parity_all) with the first <skip> tokens of every file left out: those
      are the teacher-forced evaluation segments, so the ranking is held out from them.
  m5_1_rank.py gen <out.i32> <exclude_prefix_list_comma> <cache_dir>
      frequency over the generated tokens (ids after the prompt) of the gen_* caches in <cache_dir>, leaving out
      every cache whose name starts with one of the excluded prefixes (leave-one-task-type-out).
  m5_1_rank.py mix <out.i32> <exclude_prefix_list_comma> <cache_dir> <maavo-tokenize> <model.gguf>
      relative frequency of the held-out corpus (as in `corpus`) plus relative frequency of the generated tokens (as in `gen`),
      i.e. both sources weigh the same.
Ties and unseen tokens are ordered by token id (BPE ids grow with merge order, a weak frequency proxy). The output is
the whole vocabulary as little-endian int32, most frequent first. A <out>.json beside it holds the counts summary.
"""
import sys, subprocess, re, glob, os, json, struct
import numpy as np
NV = 248320

def write(out, counts, extra):
    order = sorted(range(NV), key=lambda t: (-counts[t], t))
    np.array(order, dtype="<i4").tofile(out)
    nz = int((counts > 0).sum())
    cum = np.cumsum(counts[np.array(order)])
    tot = int(counts.sum())
    summ = {"total_tokens": tot, "distinct_tokens_seen": nz,
            "coverage": {str(v): float(cum[v - 1] / tot) for v in (4096, 8192, 16384, 32768)}}
    summ.update(extra)
    json.dump(summ, open(out + ".json", "w"), indent=2)
    print(json.dumps(summ, indent=2))

def corpus_counts(tok, model, skip):
    counts = np.zeros(NV, dtype=np.int64)
    files = {}
    for p in sorted(glob.glob("bench/corpus/*.txt")):
        b = os.path.basename(p)[:-4]
        if b == "parity_all":
            continue
        r = subprocess.run([tok, "-m", model, "--ids", "-f", p, "--no-escape"], capture_output=True, text=True, check=True)
        ids = [int(x) for x in re.search(r"\[([0-9, ]+)\]", r.stdout).group(1).split(",")]
        rest = ids[skip:]
        files[b] = {"tokens": len(ids), "used": len(rest)}
        for t in rest:
            counts[t] += 1
    return counts, files

def gen_counts(excl, cache):
    counts = np.zeros(NV, dtype=np.int64)
    used = []
    for p in sorted(glob.glob(os.path.join(cache, "gen_*.ids"))):
        b = os.path.basename(p)[:-4]
        if any(b.startswith("gen_" + e) for e in excl):
            continue
        ids = np.fromfile(p, dtype="<i4")
        meta = np.fromfile(p[:-4] + ".meta", dtype="<i4")
        gen = ids[int(meta[0]):]
        for t in gen:
            counts[t] += 1
        used.append({b: int(len(gen))})
    return counts, used

if sys.argv[1] == "corpus":
    tok, model, out = sys.argv[2:5]
    skip = int(sys.argv[5]) if len(sys.argv) > 5 else 2100
    counts, files = corpus_counts(tok, model, skip)
    write(out, counts, {"source": "bench/corpus tokens after the first %d of each file" % skip, "files": files})
elif sys.argv[1] == "gen":
    out, excl, cache = sys.argv[2:5]
    excl = [e for e in excl.split(",") if e]
    counts, used = gen_counts(excl, cache)
    write(out, counts, {"source": "generated tokens of the gen caches in " + cache, "excluded_prefixes": excl, "used": used})
elif sys.argv[1] == "mix":
    out, excl, cache, tok, model = sys.argv[2:7]
    excl = [e for e in excl.split(",") if e]
    c1, files = corpus_counts(tok, model, 2100)
    c2, used = gen_counts(excl, cache)
    # integer weights: scale both sources to the same total (the larger one)
    tot = max(c1.sum(), c2.sum())
    counts = (c1 * (tot // c1.sum()) + c2 * (tot // c2.sum())).astype(np.int64)
    write(out, counts, {"source": "held-out corpus + generated tokens, equal weight", "excluded_prefixes": excl, "files": files, "used": used})
