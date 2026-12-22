#!/usr/bin/env python3
"""M12.2: weight error of the ggml formats at their size, on (1) i.i.d. Gaussian rows and (2) the shared-expert matrices of UD-IQ4_XS, which are stored as
Q8_0 and stand in for the routed experts (no high-precision routed expert is on the disk). No importance matrix: absolute errors are worse than Unsloth's.
Prints relative MSE in dB, and the smallest rate any quantizer could reach that error with on a Gaussian source (rate-distortion bound D = 2^-2R).
usage: m12_2_sqnr.py <libggml-base.so> <gguf-py dir> <UD-IQ4_XS shard 1>"""
import ctypes, sys, math
import numpy as np
lib = ctypes.CDLL(sys.argv[1]); sys.path.insert(0, sys.argv[2])
from gguf import GGUFReader
from gguf.quants import dequantize
FP = ctypes.POINTER(ctypes.c_float)
# name: (ggml type id, bytes per 256 weights)
T = {'Q4_K': (12, 144), 'IQ4_XS': (23, 136), 'IQ3_S': (21, 110), 'IQ3_XXS': (18, 98), 'IQ2_S': (22, 82), 'IQ2_XXS': (16, 66)}
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, FP, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, FP]
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
def err(x, name):
    tid, bs = T[name]; n, w = x.shape
    x = np.ascontiguousarray(x, np.float32); dst = np.zeros(n * w // 256 * bs, np.uint8); y = np.empty_like(x)
    im = np.ones(w, np.float32)                       # flat importance (IQ2_XXS/IQ3_XXS require one)
    lib.ggml_quantize_init(tid)
    got = lib.ggml_quantize_chunk(tid, x.ctypes.data_as(FP), dst.ctypes.data, 0, n, w, im.ctypes.data_as(FP)); assert got == dst.size, (name, got, dst.size)
    f = getattr(lib, 'dequantize_row_' + name.lower().replace('_k', '_K')); f.argtypes = [ctypes.c_void_p, FP, ctypes.c_int64]
    f(dst.ctypes.data, y.ctypes.data_as(FP), x.size)
    return float(((x - y).astype(np.float64) ** 2).sum()), float((x.astype(np.float64) ** 2).sum())
rng = np.random.default_rng(1)
src = {'gaussian': [rng.standard_normal((256, 2048)).astype(np.float32)]}
r = GGUFReader(sys.argv[3]); sh = []
for t in r.tensors:
    p = t.name.split('.')
    if p[0] == 'blk' and int(p[1]) in range(0, 40, 4) and p[2] in ('ffn_gate_shexp', 'ffn_up_shexp', 'ffn_down_shexp'):
        assert t.tensor_type.name == 'Q8_0', t.name
        a = dequantize(t.data, t.tensor_type); sh.append(a.reshape(-1, a.shape[-1])[:256])
src['shared experts'] = sh
print('| source | format | bits/weight | error, dB | Gaussian bound for that error, bits | gap, bits |\n|---|---|---:|---:|---:|---:|')
for s, mats in src.items():
    for name, (tid, bs) in T.items():
        e = [err(m, name) for m in mats]; db = 10 * math.log10(sum(a / b for a, b in e) / len(e)); bpw = bs * 8 / 256
        print(f'| {s} ({len(mats)} matrices) | {name} | {bpw:.4f} | {db:.2f} | {-db/6.0206:.2f} | {bpw + db/6.0206:.2f} |')
