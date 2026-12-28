#!/usr/bin/env python3
"""Checks of model_gate.py on small made-up files. No GPU, no model."""
import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_gate  # noqa: E402


def gguf(path, kv, tensors):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
        for k, v in kv.items():
            f.write(text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v)))
        for name, dims, ty in tensors:
            f.write(text(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", ty, 0))


KV = {"general.architecture": "toy", "toy.block_count": 1, "toy.expert_count": 100, "toy.expert_used_count": 10, "toy.embedding_length": 64,
      "toy.attention.head_count": 1, "toy.attention.key_length": 64}


class GateTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = d.name

    def run_gate(self, *argv):
        out = io.StringIO()
        with patch.object(sys, "argv", ["model_gate.py", *argv]), contextlib.redirect_stdout(out):
            return model_gate.main(), out.getvalue()

    def model(self, dense, experts, **more):
        path = os.path.join(self.dir, "m.gguf")
        gguf(path, dict(KV, **more), [("output.weight", [dense], 24), ("blk.0.ffn_down_exps.weight", [experts], 24), ("token_embd.weight", [1000], 24)])
        return path

    def test_fit(self):
        code, out = self.run_gate("fit", self.model(10**9, 10**10), "--ctx", "1024")
        self.assertEqual(code, 0, out)
        self.assertIn("limit of plain decode with everything in VRAM: 312 tok/s (2.00 GB per token", out)   # 624 / (1 + 10 * 10 / 100)
        self.assertIn("experts in VRAM: 100%", out)

    def test_fit_no_go(self):
        self.assertEqual(self.run_gate("fit", self.model(17 * 10**9, 10**9), "--ctx", "1024")[0], 1)          # does not fit in VRAM
        self.assertEqual(self.run_gate("fit", self.model(10**9, 40 * 10**9), "--ctx", "1024")[0], 1)          # does not fit in RAM
        self.assertEqual(self.run_gate("fit", self.model(10**9, 10**10), "--ctx", "1024", "--baseline", "400")[0], 1)

    def test_fit_unknown_cache(self):
        path = self.model(10**9, 10**9, **{"toy.ssm.state_size": 8})
        self.assertEqual(self.run_gate("fit", path)[0], 3)
        self.assertEqual(self.run_gate("fit", path, "--kv-mib", "100")[0], 0)

    def log(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_correct(self):
        good = self.log("good", "Mean    KLD:   0.004350 ±   0.0002\nSame top p: 98.513 ± 0.240\n")
        bad = self.log("bad", "Mean    KLD:   0.004350 ±   0.0002\nSame top p: 97.9 ± 0.240\n")
        ours = self.log("ours", "4092 positions: mean KLD 0.069874, same top token 84.115%\n")
        yard = self.log("yard", "kl_divergence: computing over 4 chunks, n_ctx=2048, batch_size=512\nMean    KLD:   0.071816 ±   0.0002\n")
        self.assertEqual(self.run_gate("correct", "--chat", good, "--raw", ours, "--yardstick", yard)[0], 0)
        self.assertEqual(self.run_gate("correct", "--chat", good, bad, "--raw", ours, "--yardstick", yard)[0], 1)
        self.assertEqual(self.run_gate("correct", "--chat", ours, "--raw", ours, "--yardstick", yard)[0], 3)
        short = self.log("short", "1023 positions: mean KLD 0.01, same top token 84.115%\n")
        self.assertEqual(self.run_gate("correct", "--chat", good, "--raw", short, "--yardstick", yard)[0], 3)

    def results(self, name, decode, unavailable=None):
        d = os.path.join(self.dir, name)
        os.mkdir(d)
        s = {"decode_tps": {"median": decode}, "prefill_tps": {"median": 1000.0 + decode}}
        with open(os.path.join(d, "results.json"), "w", encoding="utf-8") as f:
            json.dump({"results": [{"case": "long-4k", "group": "long", "summary": s, "unavailable": unavailable}]}, f)
        return d

    def test_fast(self):
        a, b, c = self.results("a", 120.0), self.results("b", 110.0), self.results("c", 100.0)

        def fast(ours, baseline, plain="110"):
            return self.run_gate("fast", "--ours", *ours, "--baseline", *baseline, "--plain", plain, "--limit", "235")[0]
        self.assertEqual(fast([a, a], [c, b]), 0)
        self.assertEqual(fast([a, a], [c, b], "106"), 0)   # exactly the share of Qwen4
        self.assertEqual(fast([a, c], [b, b]), 1)
        self.assertEqual(fast([a, a], [b, b], "50"), 1)
        self.assertEqual(fast([a], [b, b]), 3)
        self.assertEqual(fast([a, self.results("broken", 200.0, "only 1 of 3 repetitions succeeded")], [b, b]), 3)


if __name__ == "__main__":
    unittest.main()
