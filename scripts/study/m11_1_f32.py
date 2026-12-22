#!/usr/bin/env python3
"""M11.1: copies a GGUF with every BF16 tensor widened to F32 (exact: BF16 is the upper half of F32).

    m11_1_f32.py IN.gguf OUT.gguf

With F32 weights llama.cpp's CPU backend multiplies in F32, so the comparison with maavo-vision is free of its BF16 activations.
"""
import struct
import sys

import numpy as np

SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
F32, BF16 = 0, 30
ALIGN = 32


def main(src, dst):
    m = np.memmap(src, dtype=np.uint8, mode="r")
    pos = 0

    def u(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, m, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    def skip_value(t):
        nonlocal pos
        if t == 8:
            n = u("Q")
            pos += n
        elif t == 9:
            et, n = u("I"), u("Q")
            for _ in range(n if et in (8, 9) else 0):
                skip_value(et)
            if et not in (8, 9):
                pos += n * SCALAR[et]
        else:
            pos += SCALAR[t]

    if bytes(m[:4]) != b"GGUF":
        sys.exit("not a GGUF file")
    pos = 4
    version, n_tensors, n_kv = u("I"), u("Q"), u("Q")
    kv_start = pos
    for _ in range(n_kv):
        n = u("Q")
        if bytes(m[pos:pos + n]) == b"general.alignment":
            sys.exit("unsupported: general.alignment is set")
        pos += n
        skip_value(u("I"))
    kvs = bytes(m[kv_start:pos])
    tensors = []
    for _ in range(n_tensors):
        n = u("Q")
        name = bytes(m[pos:pos + n])
        pos += n
        dims = [u("Q") for _ in range(u("I"))]
        tensors.append((name, dims, u("I"), u("Q")))
    data = (pos + ALIGN - 1) // ALIGN * ALIGN

    head = b"GGUF" + struct.pack("<IQQ", version, n_tensors, n_kv) + kvs
    off, offsets = 0, []
    for name, dims, t, _ in tensors:
        if t not in (F32, BF16):
            sys.exit(f"unsupported: tensor {name.decode()} has type {t}")
        off = (off + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(off)
        head += struct.pack("<Q", len(name)) + name + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", F32, off)
        off += 4 * int(np.prod(dims))
    head += b"\0" * (-len(head) % ALIGN)
    with open(dst, "wb") as f:
        f.write(head)
        for (_, dims, t, o), new in zip(tensors, offsets):
            f.write(b"\0" * (len(head) + new - f.tell()))
            n = int(np.prod(dims))
            if t == F32:
                f.write(m[data + o:data + o + 4 * n])
            else:
                f.write((np.frombuffer(m, "<u2", n, data + o).astype("<u4") << 16).tobytes())
    print(f"{dst}: {n_tensors} tensors, {sum(t == BF16 for _, _, t, _ in tensors)} widened")


main(*sys.argv[1:]) if len(sys.argv) == 3 else sys.exit(__doc__)
