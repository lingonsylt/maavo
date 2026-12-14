#!/usr/bin/env python3
"""Differential-fuzz input generator for scripts/tokenizer/run_fuzz.sh. Writes hex records, one per line.
Usage: gen_fuzz.py OUT_PREFIX SEED N_RANDOM
  OUT_PREFIX.allcpt.hex   every non-surrogate codepoint in 4 contexts (a{c}b, ' {c}x', '{c}\\n', "'{c}1")
  OUT_PREFIX.random.hex   N random strings from weighted alphabets (all categories, specials, invalid bytes)
Offline tooling only."""
import random, sys

prefix, seed, n_random = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rnd = random.Random(seed)

def enc(s):
    return s if isinstance(s, bytes) else s.encode("utf-8", "surrogatepass")

with open(prefix + ".allcpt.hex", "w") as f:
    for c in range(0x110000):
        if 0xD800 <= c <= 0xDFFF:
            continue
        ch = chr(c)
        for ctx in ("a%sb", " %sx", "%s\n", "'%s1"):
            f.write(enc(ctx % ch).hex() + "\n")

specials = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<|fim_prefix|>", "<|file_sep|>", "<|vision_start|>", "<|image_pad|>", "<tts_pad>", "[PAD248077]", "<|im_sta"]
pools = [
    (20, [chr(c) for c in range(0x61, 0x7B)] + [chr(c) for c in range(0x41, 0x5B)]),
    (6, [str(i) for i in range(10)]),
    (6, [" ", " ", " ", "  ", "\t", "\n", "\n\n", "\r\n", "\r", " ", "　", " ", " ", "\u0085", "​"]),
    (8, list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")),
    (4, ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'RE", "’s"]),
    (5, [chr(c) for c in range(0xE0, 0x180)]),
    (4, [chr(c) for c in range(0x300, 0x370)]),            # combining marks
    (3, [chr(c) for c in range(0x4E00, 0x4E80)] + [chr(c) for c in range(0x3040, 0x3090)]),
    (2, [chr(c) for c in range(0xAC00, 0xAC40)]),
    (2, [chr(c) for c in range(0x400, 0x460)] + [chr(c) for c in range(0x5D0, 0x5F0)] + [chr(c) for c in range(0x620, 0x660)]),
    (2, [chr(c) for c in range(0x900, 0x980)] + [chr(c) for c in range(0xE00, 0xE60)]),
    (2, [chr(c) for c in range(0x1F300, 0x1F340)] + ["‍", "️", "\U0001f3fd"]),
    (2, [chr(c) for c in (0x660, 0x661, 0x6F1, 0x966, 0xB2, 0x2160, 0xFF11, 0x2460, 0xBD)]),
    (1, [chr(c) for c in (0xFFFD, 0xFEFF, 0xE000, 0x10FFFF, 0x2028, 0x2029, 0xAD, 0x00)]),
    (1, specials),
    (1, [bytes([b]) for b in (0x80, 0xBF, 0xC0, 0xC3, 0xE2, 0xED, 0xF0, 0xF4, 0xF8, 0xFF)]),
]
weights = [w for w, _ in pools]
with open(prefix + ".random.hex", "w") as f:
    for _ in range(n_random):
        parts = []
        for _ in range(rnd.randint(1, 40)):
            _, pool = rnd.choices(pools, weights)[0]
            parts.append(enc(rnd.choice(pool)))
        f.write(b"".join(parts).hex() + "\n")
