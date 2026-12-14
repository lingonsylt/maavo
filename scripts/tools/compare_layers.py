#!/usr/bin/env python3
"""Compare maavo-ref --dump-layers output with llama-eval-callback output, layer by layer.

Usage:  python3 -I scripts/tools/compare_layers.py <eval-callback log> <dump dir> [--names l_last,ffn_out]

llama-eval-callback prints, per tensor, the first/last 3 entries along every dimension
(all entries when a dimension has <= 6) and the float32 `sum` of ALL entries. For each tensor
this script compares (a) the printed entries against the same logical entries of our dump and
(b) the printed total against our total. Reports per tensor: max |diff| of printed entries,
relative to the mean |value| of the tensor, and total diff relative to sum|x|. Prints the first
tensor (in graph order) whose sampled relative error exceeds --tol.
Our tap names map to llama's: inp_hc <-> hc_init, mixer_out <-> linear_attn_out (GDN) / attn_output (QSA), ffn_out <-> ffn_out, l_last <-> l_last,
result_norm <-> result_norm. Requires numpy.
"""
import argparse, json, math, os, re, sys
import numpy as np

HDR = re.compile(r"common_debug_cb_eval:\s+(.+?) = \((\w+)\)\s+(\S+)\(.*\) = \{([\d, ]+)\}")
SUM = re.compile(r"^\s*sum = ([-+0-9.eE]+|nan|inf|-inf)\s*$")
NUM = re.compile(r"-?\d+\.\d+|nan|-?inf|-?\d+")

def printed_indices(ne, n=3):
    """Logical (i3,i2,i1,i0) of every printed entry, in print order (mirrors common/debug.cpp)."""
    out = []
    i3 = 0
    for i3 in range(ne[3]):
        i2 = 0
        while i2 < ne[2]:
            if i2 == n and ne[2] > 2 * n:
                i2 = ne[2] - n
            i1 = 0
            while i1 < ne[1]:
                if i1 == n and ne[1] > 2 * n:
                    i1 = ne[1] - n
                i0 = 0
                while i0 < ne[0]:
                    if i0 == n and ne[0] > 2 * n:
                        i0 = ne[0] - n
                    out.append((i3, i2, i1, i0))
                    i0 += 1
                i1 += 1
            i2 += 1
    return out

def ne_of(t):
    return t["ne"][0]

def parse_log(path):
    tensors = []  # (name, ne, values, sum) in graph order
    cur = None
    for line in open(path, errors="replace"):
        m = HDR.search(line)
        if m:
            if cur: tensors.append(cur)
            ne = [int(x) for x in m.group(4).split(",")]
            cur = {"name": m.group(1), "type": m.group(2), "ne": ne, "vals": [], "sum": None}
            continue
        if cur is None: continue
        s = SUM.match(line)
        if s:
            cur["sum"] = float(s.group(1)); continue
        t = line.strip()
        if t.startswith("[") and "]" in t and not t.startswith("[,") and NUM.search(t):
            body = t[1:t.rindex("]")]
            cur["vals"].extend(float(x) for x in NUM.findall(body))
    if cur: tensors.append(cur)
    return tensors

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log"); ap.add_argument("dump")
    ap.add_argument("--names", default="hc_init,hc_norm,hc_gate,hc_inject,hc_mixed,linear_attn_qkvz,gate,beta_sigmoid,conv_output_silu,final_output,linear_attn_out,attn_output,ffn_moe_logits,ffn_moe_out,ffn_out,l_last,result_norm")
    ap.add_argument("--tol", type=float, default=0.05, help="relative sampled error that counts as divergence")
    a = ap.parse_args()
    ours_name = {"hc_init": "inp_hc", "ffn_out": "ffn_out", "l_last": "l_last", "result_norm": "result_norm",
                 "linear_attn_out": "mixer_out", "attn_output": "mixer_out",
                 "hc_mixed": ["hc_mixed_attn", "hc_mixed_ffn"], "hc_norm": ["hc_norm_attn", "hc_norm_ffn"],
                 "hc_gate": ["hc_gate_attn", "hc_gate_ffn"], "hc_inject": ["hc_inject_attn", "hc_inject_ffn"],  # llama emits two per layer, attn first
                 "linear_attn_qkvz": "linear_attn_qkvz", "conv_output_silu": "conv_output_silu", "gate": "gate",
                 "beta_sigmoid": "beta_sigmoid", "final_output": "final_output",
                 "ffn_moe_logits": "ffn_moe_logits", "ffn_moe_out": "ffn_moe_out"}
    seen = {}
    want = a.names.split(",")
    idx = json.load(open(os.path.join(a.dump, "index.json")))
    files = {(t["name"], t["layer"]): t for t in idx["tensors"]}
    rows, first_bad = [], None
    for t in parse_log(a.log):
        m = re.match(r"^(.*?)(?:-(\d+))?$", t["name"])
        base, il = m.group(1), int(m.group(2)) if m.group(2) is not None else -1
        if base not in want or base not in ours_name: continue
        nm = ours_name[base]
        if isinstance(nm, list):
            k = (base, il); nm = nm[min(seen.get(k, 0), len(nm) - 1)]; seen[k] = seen.get(k, 0) + 1
        key = (nm, il)
        if key not in files:
            rows.append((t["name"], "no dump")); continue
        f = files[key]
        if base == "attn_output" and ne_of(t) != f["width"]:
            continue  # GDN's recurrence output is also called attn_output in llama; only QSA's matches mixer_out
        arr = np.fromfile(os.path.join(a.dump, f["file"]), dtype="<f4")
        ne = t["ne"]
        if arr.size != f["tokens"] * f["width"]: rows.append((t["name"], "bad dump size")); continue
        n_tok = f["tokens"]
        W = f["width"]
        last_only = False
        if math.prod(ne) != arr.size:
            # llama crops the last layers to the output rows (the last token only)
            if math.prod(ne) == (arr.size // n_tok) and ne[-1 if ne[3] != 1 else 2] in (1,) or math.prod(ne) == W:
                arr = arr[-W:]
                last_only = True
            else:
                rows.append((t["name"], f"size mismatch llama {math.prod(ne)} vs ours {arr.size}")); continue
        ind = printed_indices(ne)
        if len(ind) != len(t["vals"]):
            rows.append((t["name"], f"parsed {len(t['vals'])} values, expected {len(ind)}")); continue
        flat = np.array([((i3 * ne[2] + i2) * ne[1] + i1) * ne[0] + i0 for i3, i2, i1, i0 in ind])
        mine = arr[flat].astype(np.float64)
        theirs = np.array(t["vals"])
        rms = max(float(np.sqrt(np.mean(theirs ** 2))), 1e-30)
        err = float(np.sqrt(np.mean((mine - theirs) ** 2))) / rms     # rms diff / rms value over the printed entries
        errmax = float(np.max(np.abs(mine - theirs) / (np.abs(theirs) + rms)))
        sum_ours = float(np.sum(arr, dtype=np.float64))
        sum_err = abs(sum_ours - t["sum"]) / max(float(np.sum(np.abs(arr), dtype=np.float64)), 1e-30) if t["sum"] is not None else float("nan")
        rows.append((t["name"], f"{'(last tok) ' if last_only else ''}sampled rms(d)/rms(x) = {err:.3e} max|d|/(|x|+rms) = {errmax:.2e}  sum(llama) = {t['sum']:.4f} sum(ours) = {sum_ours:.4f}   |dsum|/sum|x| = {sum_err:.3e}"))
        if first_bad is None and (err > a.tol or not math.isfinite(err)):
            first_bad = t["name"]
    for n, s in rows: print(f"{n:16s} {s}")
    print("first divergence beyond tol %.3g: %s" % (a.tol, first_bad or "none"))

if __name__ == "__main__":
    main()
