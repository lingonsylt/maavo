#!/usr/bin/env python3
"""Generate dequantization fixtures from gguf-py (ref/llama.cpp/gguf-py, MIT) for
tests/test_dequant.cpp. For each type: random blocks (fp16 scale fields forced to
finite values) and gguf-py's dequantized float32 output.

Run: python3 -I scripts/tools/gen_quant_fixtures.py
Output: tests/fixtures/quant/<TYPE>.blocks and <TYPE>.f32 (little-endian), seed fixed.
"""
import os, sys
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(root, "ref/llama.cpp/gguf-py"))
import numpy as np
from gguf import GGMLQuantizationType as Q
from gguf import quants

rng = np.random.default_rng(20261211)
NB = 24  # blocks per type
# type -> (enum, offsets of fp16 scale fields inside a block)
SPEC = {
    "Q8_0": (Q.Q8_0, [0]),
    "Q4_K": (Q.Q4_K, [0, 2]),
    "Q5_K": (Q.Q5_K, [0, 2]),
    "Q6_K": (Q.Q6_K, [208]),
    "IQ4_NL": (Q.IQ4_NL, [0]),
    "IQ4_XS": (Q.IQ4_XS, [0]),
    "IQ3_XXS": (Q.IQ3_XXS, [0]),
    "IQ2_XXS": (Q.IQ2_XXS, [0]),
}
outdir = os.path.join(root, "tests/fixtures/quant")
os.makedirs(outdir, exist_ok=True)
for name, (qt, offs) in SPEC.items():
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    blocks = rng.integers(0, 256, size=(NB, ts), dtype=np.uint8)
    for off in offs:
        # a mix of magnitudes and signs, always finite (also exercises tiny and large scales)
        scale = (rng.standard_normal(NB) * np.exp(rng.uniform(-6, 2, NB))).astype(np.float16)
        blocks[:, off:off + 2] = scale.view(np.uint8).reshape(NB, 2)
    out = quants.dequantize(blocks, qt).astype(np.float32)
    assert out.shape == (NB, bs), (out.shape, bs)
    assert np.isfinite(out).all(), name
    blocks.tofile(os.path.join(outdir, name + ".blocks"))
    out.reshape(-1).astype("<f4").tofile(os.path.join(outdir, name + ".f32"))
    print("%-8s block_elems=%d block_bytes=%d blocks=%d" % (name, bs, ts, NB))

# F16 / BF16 / F32: plain conversions, include subnormals, inf excluded
n = 2048
h = rng.integers(0, 65536, size=n, dtype=np.uint16)
h[(h & 0x7C00) == 0x7C00] &= 0x83FF  # drop inf/nan patterns
h.astype("<u2").tofile(os.path.join(outdir, "F16.blocks"))
h.view(np.float16).astype(np.float32).astype("<f4").tofile(os.path.join(outdir, "F16.f32"))
b = rng.integers(0, 65536, size=n, dtype=np.uint16)
b[(b & 0x7F80) == 0x7F80] &= 0x807F
b.astype("<u2").tofile(os.path.join(outdir, "BF16.blocks"))
(b.astype(np.uint32) << 16).view(np.float32).astype("<f4").tofile(os.path.join(outdir, "BF16.f32"))
f = rng.standard_normal(n).astype("<f4")
f.tofile(os.path.join(outdir, "F32.blocks")); f.tofile(os.path.join(outdir, "F32.f32"))
print("F16/BF16/F32 elements=%d" % n)

# IQ2_XS and IQ2_S (needed by the UD-IQ2_XXS files, task M2.2): a separate generator so the fixtures above stay unchanged.
rng2 = np.random.default_rng(20261212)
for name, (qt, offs) in {"IQ2_XS": (Q.IQ2_XS, [0]), "IQ2_S": (Q.IQ2_S, [0])}.items():
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    blocks = rng2.integers(0, 256, size=(NB, ts), dtype=np.uint8)
    for off in offs:
        scale = (rng2.standard_normal(NB) * np.exp(rng2.uniform(-6, 2, NB))).astype(np.float16)
        blocks[:, off:off + 2] = scale.view(np.uint8).reshape(NB, 2)
    out = quants.dequantize(blocks, qt).astype(np.float32)
    assert out.shape == (NB, bs) and np.isfinite(out).all(), name
    blocks.tofile(os.path.join(outdir, name + ".blocks"))
    out.reshape(-1).astype("<f4").tofile(os.path.join(outdir, name + ".f32"))
    print("%-8s block_elems=%d block_bytes=%d blocks=%d" % (name, bs, ts, NB))

# IQ3_S (needed by the UD-IQ3_XXS files, task M4.1): again a separate generator so the fixtures above stay unchanged.
rng3 = np.random.default_rng(20261213)
for name, (qt, offs) in {"IQ3_S": (Q.IQ3_S, [0])}.items():
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    blocks = rng3.integers(0, 256, size=(NB, ts), dtype=np.uint8)
    for off in offs:
        scale = (rng3.standard_normal(NB) * np.exp(rng3.uniform(-6, 2, NB))).astype(np.float16)
        blocks[:, off:off + 2] = scale.view(np.uint8).reshape(NB, 2)
    out = quants.dequantize(blocks, qt).astype(np.float32)
    assert out.shape == (NB, bs) and np.isfinite(out).all(), name
    blocks.tofile(os.path.join(outdir, name + ".blocks"))
    out.reshape(-1).astype("<f4").tofile(os.path.join(outdir, name + ".f32"))
    print("%-8s block_elems=%d block_bytes=%d blocks=%d" % (name, bs, ts, NB))

# Q4_1 (the engram table of the abliterated file, task M12.1): again a separate generator so the fixtures above stay unchanged.
rng4 = np.random.default_rng(20261222)
for name, (qt, offs) in {"Q4_1": (Q.Q4_1, [0, 2])}.items():
    bs, ts = quants.GGML_QUANT_SIZES[qt]
    blocks = rng4.integers(0, 256, size=(NB, ts), dtype=np.uint8)
    for off in offs:
        scale = (rng4.standard_normal(NB) * np.exp(rng4.uniform(-6, 2, NB))).astype(np.float16)
        blocks[:, off:off + 2] = scale.view(np.uint8).reshape(NB, 2)
    out = quants.dequantize(blocks, qt).astype(np.float32)
    assert out.shape == (NB, bs) and np.isfinite(out).all(), name
    blocks.tofile(os.path.join(outdir, name + ".blocks"))
    out.reshape(-1).astype("<f4").tofile(os.path.join(outdir, name + ".f32"))
    print("%-8s block_elems=%d block_bytes=%d blocks=%d" % (name, bs, ts, NB))
