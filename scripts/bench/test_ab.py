"""CPU checks for the paired driver. No engine process or model is required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import ab
else:
    import ab


class BatchTest(unittest.TestCase):
    def test_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hip").mkdir()
            binary = root / "tool"
            binary.write_bytes(b"abc")
            (root / "hip/window.co").write_bytes(b"abc")
            override = root / "test.co"
            override.write_bytes(b"")
            metadata = ab.hashes(str(binary), {"MAAVO_CODE_decode_window": str(override)})
            self.assertEqual(metadata["exe"]["sha256"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            self.assertEqual(metadata["window.co"]["sha256"], metadata["exe"]["sha256"])
            self.assertNotEqual(metadata["MAAVO_CODE_decode_window"]["sha256"], metadata["exe"]["sha256"])

    def test_arm_log_and_rebuild(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "hip").mkdir()
            binary = root / "tool"
            binary.write_bytes(b"fixture")
            obj = root / "hip/window.co"
            obj.write_bytes(b"original")
            var = ab.parse_variant("A=default", str(binary))
            args = SimpleNamespace(extra="", log_dir=d, lens="4096", ns="1", runs=1, n=1, warm=1, ctx=8192)
            with patch.object(ab.subprocess, "Popen") as start, contextlib.redirect_stdout(io.StringIO()):
                proc = start.return_value.__enter__.return_value
                proc.returncode = 0
                proc.communicate.return_value = ("PASS L=4096 N=1: median of run means 1 ms/pass", "")
                ab.run_one(var, args, "model", "mtp", None, "r0_A")
                self.assertEqual(json.loads((root / "r0_A.arm.json").read_text()), var["arms"][0]["hashes"])
                obj.write_bytes(b"rebuilt")
                with self.assertRaisesRegex(SystemExit, "changed between rounds"):
                    ab.run_one(var, args, "model", "mtp", None, "r1_A")
                start.assert_called_once()

    def test_descendants(self):
        rows = "10 1 maavo-long\n11 10 ninja\n12 11 hipcc\n13 1 cmake\n14 1 maavo-server\n15 1 ninja\n16 1 hipcc"
        with patch.object(ab.subprocess, "check_output", return_value=rows):
            self.assertEqual(ab.competitors(10), [(13, "cmake"), (14, "maavo-server"), (15, "ninja"), (16, "hipcc")])

    def batch(self, start, rounds, busy=False):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "summary.json"
            args = ["ab", "--bin", __file__, "--rounds", str(rounds), "--out", str(output), "A=default", "B=default"]
            loads = iter([(start, 100)] + [(4, 100)] * (rounds * 4 + 1))
            jobs = iter([[], [(7, "ninja")] if busy else []] + [[]] * (rounds * 4))
            def fixture(var, *_):
                return {(4096, 1): 2 if var["label"] == "A" else 1}, 0, ""
            with (patch.object(ab.sys, "argv", args), patch.object(ab.glob, "glob", return_value=["fixture"]),
                  patch.object(ab, "sysload", side_effect=loads), patch.object(ab, "competitors", side_effect=jobs),
                  patch.object(ab, "run_one", side_effect=fixture), contextlib.redirect_stdout(io.StringIO())):
                ab.main()
            data = json.loads(output.read_text())
            self.assertEqual(len(data["observations"]), rounds * 4 + 2)
            return data["valid"], data["cells"]["4096|1"]["verdict"]

    def test_one_pair(self):
        self.assertIn("unavailable", self.batch(1, 1)[1])

    def test_start_load(self):
        self.assertEqual(self.batch(3, 2), (True, "B faster"))
        self.assertEqual(self.batch(3.01, 2), (False, "INVALID: discard batch"))

    def test_competing_job(self):
        self.assertEqual(self.batch(1, 2, True), (False, "INVALID: discard batch"))


if __name__ == "__main__":
    unittest.main()
