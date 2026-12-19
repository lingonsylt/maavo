"""CPU-only checks for the sampler timing driver."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import ab_sampler as driver
else:
    import ab_sampler as driver


def fixture(draw=10):
    rows = [f"sampler wall time, median of 200 [us]: {p:<52} plain draw {draw}   draft step 4.5   verify k=2 13.2   |  host alternative"
            for p in driver.PROFILES]
    return "\n".join(rows + ["[ ok ] smpgpu_timing (4.3 s)", "1 ran, 0 failed, 4.3 s", ""])


class SamplerTest(unittest.TestCase):
    def test_parse(self):
        rows = driver.parse(fixture())
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows["T=0.7"], {"plain draw": 10, "draft step": 4.5, "verify k=2": 13.2})

    def test_invalid_profiles_and_failures(self):
        valid = fixture()
        lines = valid.splitlines()
        for bad in ("SKIPPED: unavailable\n" + valid, valid.replace("[ ok ]", "[FAIL]"),
                    valid.replace("0 failed", "1 failed"), "\n".join(lines[1:]),
                    lines[0] + "\n" + valid, valid.replace("T=0.7", "T=0.8"),
                    valid.replace("median of 200", "median of 2"), valid.replace("verify k=2", "verify k=3"),
                    fixture("nan"), fixture("inf"), fixture(0), fixture(-1)):
            with self.subTest(case=bad[:100]), self.assertRaises(ValueError):
                driver.parse(bad)

    def test_one_pair(self):
        row = driver.parse(fixture())
        cell = driver.summarize([dict(a=row, b=row)])["T=0.7"]["draft step"]
        self.assertIn("unavailable", cell["verdict"])
        self.assertNotIn("t_ci", cell)

    def test_paired_aggregation(self):
        pairs = [dict(a=driver.parse(fixture(a)), b=driver.parse(fixture(b))) for a, b in [(20, 19), (100, 97)]]
        cells = driver.summarize(pairs)
        draw = cells["T=0.7"]["plain draw"]
        self.assertEqual(draw["d"], [-1, -3])
        self.assertEqual(draw["mean_d"], -2)
        self.assertEqual(draw["median_A"], 60)
        self.assertEqual(draw["verdict"], "no difference resolved")
        self.assertEqual(draw["boot_ci"], (-3, -1))
        self.assertEqual(cells["greedy + repeat penalty"]["verify k=2"]["d"], [0, 0])

    def test_batch_guards(self):
        for start, jobs, existing in [(3.01, [], False), (1, [(4, "ninja")], False), (1, [], True)]:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / "new"
                if existing:
                    out.mkdir()
                argv = ["ab_sampler", "--log-dir", str(out), "a", "b"]
                with (patch.object(driver.sys, "argv", argv), patch.object(driver, "require_lock"),
                      patch.object(driver.ab, "sysload", return_value=(start, 10)),
                      patch.object(driver.ab, "competitors", return_value=jobs),
                      patch.object(driver.subprocess, "check_output", return_value="uptime"),
                      patch.object(driver, "run_arm") as run, self.assertRaises((ValueError, FileExistsError))):
                    driver.main()
                run.assert_not_called()

    def test_lock_required(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(driver.os.environ, XDG_RUNTIME_DIR=d):
            path = Path(d) / "maavo-gpu.lock"
            path.touch()
            with self.assertRaisesRegex(ValueError, "gpu_run.sh"):
                driver.require_lock()
            with path.open() as lock:
                driver.fcntl.flock(lock, driver.fcntl.LOCK_EX)
                driver.require_lock()

    def test_abba_order(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "new"
            argv = ["ab_sampler", "--log-dir", str(out), "--rounds", "2", "a", "b"]
            with (patch.object(driver.sys, "argv", argv), patch.object(driver, "require_lock"),
                  patch.object(driver.ab, "sysload", side_effect=[(3, 10), (4, 10)]),
                  patch.object(driver.ab, "competitors", return_value=[]),
                  patch.object(driver.subprocess, "check_output", return_value="uptime"),
                  patch.object(driver, "run_arm", side_effect=[driver.parse(fixture(x)) for x in (11, 10, 20, 21)]) as run,
                  patch.object(driver.ab, "ci_boot", return_value=(-1, -1)), patch("builtins.print")):
                driver.main()
            self.assertEqual([call.args[1] for call in run.call_args_list], ["a0", "b0", "b1", "a1"])
            cell = json.loads((out / "summary.json").read_text())["cells"]["T=0.7"]["plain draw"]
            self.assertEqual(cell["d"], [-1, -1])
            self.assertEqual(cell["verdict"], "B faster")

    def test_arm_artifacts_and_exit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            first, changed = {"sampler.co": "one"}, {"sampler.co": "two"}
            with (patch.object(driver.ab, "hashes", side_effect=[first, changed, changed, first]),
                  patch.object(driver.subprocess, "Popen") as start):
                proc = start.return_value.__enter__.return_value
                proc.communicate.return_value = (fixture(), None)
                proc.returncode = 0
                def run():
                    return driver.run_arm(root / "tool", "a0", root, {"a": first}, lambda *_: None)
                with self.assertRaisesRegex(ValueError, "during execution"):
                    run()
                self.assertEqual(json.loads((root / "a0.arm.json").read_text()), first)
                with self.assertRaisesRegex(ValueError, "between rounds"):
                    run()
                start.assert_called_once()
                proc.returncode = 1
                with self.assertRaisesRegex(ValueError, "test exited"):
                    run()


if __name__ == "__main__":
    unittest.main()
