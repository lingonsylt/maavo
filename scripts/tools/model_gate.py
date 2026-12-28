#!/usr/bin/env python3
"""The pass/fail checks of a new engine (docs/RUNBOOK_new_model.md). Standard library only; nothing here uses the GPU.

  model_gate.py fit MODEL.gguf [--ctx 131072] [--baseline TOK_S]         step 1: does it fit this PC, and how fast could it be?
  model_gate.py correct --chat LOG... --raw OUR_LOG --yardstick LOG    step 2: logits against llama.cpp
  model_gate.py fast --ours DIR... --baseline DIR... --plain TOK_S --limit TOK_S   step 4: faster than the baseline, and as near its own limit as Qwen4?

Exit code: 0 pass, 1 fail, 2 wrong use, 3 unavailable (something the check needs is missing).
"""
import argparse
import json
import os
import re
import struct
import sys

VRAM_GBS = 624.0        # rated bandwidth of the RX 7800 XT
PCIE_GBS = 28.7         # a kernel reading pinned host memory, measured (docs/reports/task_m0.2_report.md)
VRAM_MIB = 16368
DESKTOP_MIB = 1024      # held by a desktop with one monitor
SCRATCH_MIB = 512       # buffers of the engine
QWEN4_EFFICIENCY = 106 / 235    # plain decode of Qwen4 (docs/archive/MASTER_PLAN.md) against the limit that `fit` prints for its file
MAX_CHAT_KLD, MIN_CHAT_TOP1 = 0.01, 98.0

# ggml type: (name, elements per block, bytes per block)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84),
         11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 104),
         19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
         24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4)}


class Unavailable(Exception):
    pass


def read_gguf(path):
    """(key values, [(name, dims, type, bytes)]) of all shards; arrays longer than 4096 come back as their length."""
    m = re.search(r"-00001-of-(\d{5})\.gguf$", path)
    paths = [path] if not m else [path.replace("-00001-of-", "-%05d-of-" % (i + 1)) for i in range(int(m.group(1)))]
    kv, tensors = {}, []
    for p in paths:
        try:
            f = open(p, "rb")
        except OSError as e:
            raise Unavailable(str(e))
        with f:
            def num(c):
                return struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]

            def text():
                return f.read(num("Q")).decode("utf-8", "replace")

            def value(t):
                if t == 8:
                    return text()
                if t == 9:
                    et, n = num("I"), num("Q")
                    v = [value(et) for _ in range(n)]
                    return v if n <= 4096 else n
                return num({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
            if f.read(4) != b"GGUF":
                raise Unavailable("%s is not a GGUF file" % p)
            num("I")
            n_tensors, n_kv = num("Q"), num("Q")
            for _ in range(n_kv):
                k = text()
                v = value(num("I"))
                kv.setdefault(k, v)
            for _ in range(n_tensors):
                name = text()
                dims = [num("Q") for _ in range(num("I"))]
                t = num("I")
                num("Q")
                if t not in TYPES:
                    raise Unavailable("tensor %s has the unknown type %d" % (name, t))
                n = 1
                for d in dims:
                    n *= d
                tensors.append((name, dims, TYPES[t][0], n // TYPES[t][1] * TYPES[t][2]))
    return kv, tensors


def kv_cache_bytes(kv, arch, n_layer, ctx):
    """F16 keys and values, or None when the file does not describe them in the usual way."""
    def get(k, default=None):
        return kv.get("%s.%s" % (arch, k), default)
    heads, dim = get("attention.head_count"), get("attention.key_length")
    kv_heads = get("attention.head_count_kv", heads)
    if dim is None and isinstance(heads, int) and heads:
        dim = get("embedding_length") // heads
    if not dim or kv_heads is None or any(".kv_lora" in k or "_mla" in k for k in kv):
        return None
    recurrent = get("attention.recurrent_layers")
    if recurrent is None and any(k.startswith(arch + ".ssm.") for k in kv):
        return None
    window, pattern, dim_swa = get("attention.sliding_window"), get("attention.sliding_window_pattern"), get("attention.key_length_swa", dim)
    total = 0
    for i in range(n_layer):
        if recurrent and recurrent[i]:
            continue
        h = kv_heads[i] if isinstance(kv_heads, list) else kv_heads
        sliding = bool(window) and isinstance(pattern, list) and pattern[i]
        total += 4 * h * (dim_swa if sliding else dim) * (min(window, ctx) if sliding else ctx)
    return total


def fit(a):
    kv, tensors = read_gguf(a.model)
    arch = kv.get("general.architecture", "?")
    blocks = kv.get(arch + ".block_count", 0)
    draft_layers = kv.get(arch + ".nextn_predict_layers", 0) or 0
    n_layer = blocks - draft_layers
    n_expert, used = kv.get(arch + ".expert_count", 0) or 0, kv.get(arch + ".expert_used_count", 0) or 0
    tied = not any(t[0] == "output.weight" for t in tensors)
    size = dict.fromkeys(("experts", "dense", "rows", "draft", "vision"), 0)
    types = {}
    for name, _, ty, n in tensors:
        layer = re.match(r"blk\.(\d+)\.", name)
        if name.startswith(("v.", "mm.", "a.")):
            part = "vision"
        elif layer and int(layer.group(1)) >= n_layer:
            part = "draft"
        elif "_exps." in name and n_expert:
            part = "experts"
        elif name == "per_layer_token_embd.weight" or (name == "token_embd.weight" and not tied):
            part = "rows"
        else:
            part = "dense"
        size[part] += n
        types[ty] = types.get(ty, 0) + n
    gb, mib = 1e9, 1 << 20
    print("%s: architecture %s, %d layers, %s" % (os.path.basename(a.model), arch, n_layer, "%d experts, %d per token" % (n_expert, used) if n_expert else "no experts"))
    for part, what in (("dense", "read for every token"), ("experts", "%d of %d read per token" % (used, n_expert)), ("rows", "tables, one row per token: they can stay on the SSD, and are not counted against the RAM below"), ("draft", "draft layers"), ("vision", "vision")):
        if size[part]:
            print("  %-8s %8.2f GB  %s" % (part, size[part] / gb, what))
    print("  types: " + ", ".join("%s %.2f GB%s" % (t, n / gb, "" if t in our_kernels() else " (no shared kernel)") for t, n in sorted(types.items(), key=lambda x: -x[1]) if n > 1e7))
    cache = a.kv_mib * mib if a.kv_mib else kv_cache_bytes(kv, arch, n_layer, a.ctx)
    if cache is None:
        raise Unavailable("the file does not describe its key/value cache in the usual way: work it out and pass --kv-mib")
    print("  key/value cache at %d positions, F16: %.0f MiB%s (without recurrent state and other extras)" % (a.ctx, cache / mib, " (--kv-mib)" if a.kv_mib else ""))
    room = (VRAM_MIB - DESKTOP_MIB - SCRATCH_MIB) * mib - size["dense"] - size["draft"] - cache
    per_token = size["experts"] * used / n_expert if n_expert else 0
    limit = VRAM_GBS * gb / (size["dense"] + per_token)
    print("limit of plain decode with everything in VRAM: %.0f tok/s (%.2f GB per token at the rated %.0f GB/s)" % (limit, (size["dense"] + per_token) / gb, VRAM_GBS))
    if room < 0:
        print("NO-GO: the weights that every token reads, the draft layers and the cache are %.0f MiB larger than the VRAM" % (-room / mib))
        return 1
    held = min(1.0, room / size["experts"]) if size["experts"] else 1.0
    host = size["experts"] * (1 - held)
    print("experts in VRAM: %.0f%%, in RAM: %.1f GB" % (100 * held, host / gb))
    if host > a.ram_gb * gb:
        print("NO-GO: %.1f GB of experts in RAM, this PC can give %.1f GB (--ram-gb)" % (host / gb, a.ram_gb))
        return 1
    if host:
        blind = 1 / ((size["dense"] + per_token * held) / (VRAM_GBS * gb) + per_token * (1 - held) / (PCIE_GBS * gb))
        print("limit when the experts in VRAM are chosen blindly: %.0f tok/s; a good expert cache comes near the first limit" % blind)
    reach = limit * QWEN4_EFFICIENCY
    print("plain decode at the efficiency of the Qwen4 engine (%.0f%% of the limit): %.0f tok/s; drafting comes on top" % (100 * QWEN4_EFFICIENCY, reach))
    if a.baseline:
        print("the baseline does %.1f tok/s: drafting must give a factor of %.2f to beat it" % (a.baseline, a.baseline / reach))
        if a.baseline / reach > a.max_draft_gain:
            print("NO-GO: more than %.1f, the most that drafting has given so far" % a.max_draft_gain)
            return 1
    print("GO")
    return 0


def our_kernels():
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "kernels", "hip")
    names = {re.sub(r"^gemv_|\.hip$", "", f).upper() for f in os.listdir(d) if re.match(r"gemv_.*\.hip$", f)} if os.path.isdir(d) else set()
    return names | {"F32"}


def number(pattern, path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            found = re.findall(pattern, f.read())
    except OSError as e:
        raise Unavailable(str(e))
    if not found:
        raise Unavailable("%s has no line like '%s'" % (path, pattern))
    return float(found[-1])


def correct(a):
    ok = True
    for log in a.chat:
        kld, top1 = number(r"Mean\s+KLD:\s+(-?[\d.]+)", log), number(r"Same top p:\s+([\d.]+)", log)
        good = kld <= MAX_CHAT_KLD and top1 >= MIN_CHAT_TOP1
        ok &= good
        print("%s  conversations, %s: mean KLD %.6f (at most %g), same top token %.3f%% (at least %g%%)" % ("pass" if good else "FAIL", os.path.basename(log), kld, MAX_CHAT_KLD, top1, MIN_CHAT_TOP1))
    positions = number(r"(\d+) positions: mean KLD", a.raw)
    chunks, ctx = number(r"computing over (\d+) chunks", a.yardstick), number(r"computing over \d+ chunks, n_ctx=(\d+)", a.yardstick)
    if positions != chunks * (ctx - ctx // 2 - 1):   # llama-perplexity scores the second half of a chunk
        raise Unavailable("the two raw logs cover different positions: ours %d, the yardstick %d chunks of %d" % (positions, chunks, ctx))
    ours, other = number(r"positions: mean KLD (-?[\d.]+)", a.raw), number(r"Mean\s+KLD:\s+(-?[\d.]+)", a.yardstick)
    good = ours <= other
    ok &= good
    print("%s  raw text: mean KLD %.6f, another llama.cpp backend has %.6f" % ("pass" if good else "FAIL", ours, other))
    return 0 if ok else 1


def fast(a):
    def load(dirs):
        out = {}
        for d in dirs:
            try:
                with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
                    r = json.load(f)
            except (OSError, ValueError) as e:
                raise Unavailable(str(e))
            for c in r["results"]:
                if c.get("unavailable"):
                    raise Unavailable("%s: %s: %s" % (d, c["case"], c["unavailable"]))
                s = c["summary"]
                for what in ("decode_tps", "prefill_tps") if c["group"] == "long" else ("decode_tps",):
                    if not s.get(what):
                        raise Unavailable("%s: %s has no %s" % (d, c["case"], what))
                    out.setdefault((c["case"], what), []).append(s[what]["median"])
        return out
    if len(a.ours) < 2 or len(a.baseline) < 2:
        raise Unavailable("two runs of each side are needed, in turns: ours, baseline, baseline, ours")
    ours, base = load(a.ours), load(a.baseline)
    if set(ours) != set(base) or not ours:
        raise Unavailable("the two sides ran different cases: %s" % sorted(k[0] for k in set(ours) ^ set(base)))
    ok = True
    for k in sorted(ours):
        good = min(ours[k]) > max(base[k])   # our slowest run against the baseline's fastest
        ok &= good
        print("%s  %-9s %-8s ours %s, baseline %s" % ("pass" if good else "FAIL", k[0], k[1][:-4], " ".join("%.1f" % x for x in ours[k]), " ".join("%.1f" % x for x in base[k])))
    share = a.plain / a.limit
    good = share >= QWEN4_EFFICIENCY
    ok &= good
    print("%s  plain decode reaches %.1f%% of its limit, Qwen4 %.1f%%" % ("pass" if good else "FAIL", 100 * share, 100 * QWEN4_EFFICIENCY))
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fit")
    s.add_argument("model")
    s.add_argument("--ctx", type=int, default=131072)
    s.add_argument("--kv-mib", type=float, help="size of the key/value cache, for a model whose file does not describe it")
    s.add_argument("--ram-gb", type=float, default=17.0, help="pinned RAM; 17 GB is the most the Qwen4 engine has used on this PC")
    s.add_argument("--baseline", type=float, help="decode speed of Strata (else llama.cpp) on this model")
    s.add_argument("--max-draft-gain", type=float, default=2.0)
    s = sub.add_parser("correct")
    s.add_argument("--chat", nargs="+", required=True, metavar="LOG", help="llama-perplexity --kl-divergence against a base that our engine wrote from conversations")
    s.add_argument("--raw", required=True, metavar="LOG", help="our engine against a base of llama-perplexity on plain text")
    s.add_argument("--yardstick", required=True, metavar="LOG", help="another backend of llama.cpp against the same base and the same number of chunks")
    s = sub.add_parser("fast")
    s.add_argument("--ours", nargs="+", required=True, metavar="DIR", help="outputs of scripts/bench/server_bench.py")
    s.add_argument("--baseline", nargs="+", required=True, metavar="DIR")
    s.add_argument("--plain", type=float, required=True, help="our decode speed without drafting")
    s.add_argument("--limit", type=float, required=True, help="the first limit that `fit` printed")
    a = p.parse_args()
    try:
        return {"fit": fit, "correct": correct, "fast": fast}[a.cmd](a)
    except Unavailable as e:
        print("unavailable: %s" % e)
        return 3


if __name__ == "__main__":
    sys.exit(main())
