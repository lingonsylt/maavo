"""CPU checks for compare_replay.py using synthetic agent_replay.sh logs."""
import json
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .compare_replay import compare, compare_pi
    from .pi_tool_loop import validate
else:
    from compare_replay import compare, compare_pi
    from pi_tool_loop import validate


class ReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def batch(self, labels=("a1", "b1", "b2", "a2")):
        lines = ["[0] batch start: load 3 2 1, MemAvailable 42 kB"]
        for label in labels:
            lines.append(f"[0] {label} (warm) before server start: load 4 3 2")
            manifest = {k: {"path": k, "sha256": label[0] * 64} for k in ("exe", "window.co")}
            (self.root / f"{label}.arm.json").write_text(json.dumps(manifest))
            for s in (1, 2):
                lines.append(f"[0] {label} session {s}: client exit 0")
                name = f"{label}_s{s}"
                row = {"label": name, "turn": 0, "agent": 0, "finish": "tool_calls",
                       "sampling": {"seed": 9300}, "usage": {"prompt_tokens": 4000, "completion_tokens": s + 1,
                                 "prompt_tokens_details": {"cached_tokens": 0}},
                       "server": {"gen": s + 1, "prompt": 4000, "reused": 0, "prefill_ms": 2000},
                       "timing": {"prompt_hash": f"u{s}", "generated_hash": "u100", "dec_rounds": 1.0,
                                  "decode": 10 if label.startswith("a") else 7}}
                (self.root / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
        (self.root / "batch.log").write_text("\n".join(lines + ["[0] batch end: load 4 3 2"]))

    def test_paired_process_totals(self):
        self.batch()
        result = compare(self.root, 2)
        self.assertEqual(result["arms"]["a1"]["decode_tokens"], 3)
        self.assertEqual(result["arms"]["a1"]["ms_per_token"], 20 / 3)
        self.assertEqual(result["paired_B_minus_A_ms_per_token"], [-2, -2])
        self.assertEqual(result["verdict"], "B faster")
        self.assertEqual(result["peak_logged_load"], 4)

    def test_multiple_turns(self):
        self.batch(("a1", "b1"))
        for path in self.root.glob("*.jsonl"):
            first = path.read_text()
            path.write_text(first + first.replace('"turn": 0', '"turn": 1'))
        result = compare(self.root, 2, turns=2, pairs=1)
        self.assertEqual(result["arms"]["a1"]["decode_tokens"], 6)
        self.assertEqual(result["paired_B_minus_A_ms_per_token"], [-2])
        with self.assertRaises(ValueError):
            compare(self.root, 2, turns=1, pairs=1)

    def test_one_pair(self):
        self.batch(("a1", "b1"))
        result = compare(self.root, 2, pairs=1)
        self.assertNotIn("verdict", result)
        self.assertNotIn("t_ci95", result)
        with self.assertRaises(ValueError):
            compare(self.root, 2)

    def test_wall_can_regress_while_decode_improves(self):
        self.batch()
        log = self.root / "batch.log"
        with self.assertRaisesRegex(ValueError, "peak logged load"):
            compare(self.root, 2, end_to_end=True)
        log.write_text(log.read_text().replace("load 4", "load 2"))
        for path in self.root.glob("*.jsonl"):
            r = json.loads(path.read_text())
            r.update(wall_s=2 if path.name.startswith("a") else 3, ttft_s=0.25, first_tool_s=1,
                     n_tool_calls=1, content="", reasoning="thinking",
                     tool_calls=[{"id": path.name, "name": "read", "arguments": "{}"}])
            path.write_text(json.dumps(r) + "\n")
        self.assertEqual(compare(self.root, 2)["verdict"], "B faster")
        result = compare(self.root, 2, end_to_end=True)
        self.assertEqual(result["verdict"], "B slower")
        self.assertEqual(result["paired_B_minus_A_wall_s"], [2, 2])
        self.assertEqual(result["arms"]["b1"]["client_totals"]["first_tool_s"], 2)
        path = self.root / "b1_s2.jsonl"
        row = json.loads(path.read_text())
        for change in (dict(content="changed"), dict(reasoning=""), dict(ttft_s=None), dict(first_tool_s=4), dict(finish="length"),
                       dict(wall_s=float("nan")), dict(n_tool_calls=0),
                       dict(tool_calls=[dict(row["tool_calls"][0], arguments='{"different":true}')])):
            path.write_text(json.dumps({**row, **change}) + "\n")
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.root, 2, end_to_end=True)

    def test_pi_replies(self):
        events = []
        for i in range(1, 4):
            events.append({"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse"}})
            events.append({"type": "tool_execution_end", "toolName": "next_page", "isError": False,
                           "result": {"details": {"page": i}}})
        events.append({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop",
                       "content": [{"type": "text", "text": "maple river stone"}]}})
        events.append({"type": "agent_settled", "aborted": False})
        self.assertEqual(len(validate(events)), 4)
        for bad in (events[:-1], events[:-2] + events[-1:], events[:1] + events[2:],
                    events[:1] + [dict(events[1], isError=True)] + events[2:],
                    events[:1] + [events[3]] + events[2:]):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_pi_paired(self):
        labels = ["a1", "b1", "b2", "a2"]
        row = dict(prompt=500, reused=200, gen=20, prompt_hash="u44", generated_hash="u45", dec_rounds=8)
        def result():
            return compare_pi(self.root, labels, range(1, 3))
        for label in labels:
            data = dict(answer="maple river stone", wall_ns=10 if label[0] == "a" else 7, turns=[row] * 4)
            (self.root / f"{label}.pi.json").write_text(json.dumps(data))
        self.assertEqual(result()["paired_B_minus_A_ns"], [-3, -3])
        path = self.root / "a2.pi.json"
        for change in (dict(answer="no"), dict(wall_ns=0), dict(turns=[row] * 3),
                       dict(turns=[row] * 3 + [dict(row, generated_hash="u11")])):
            path.write_text(json.dumps({**data, **change}))
            with self.assertRaises(ValueError):
                result()
        path.unlink()
        with self.assertRaises(ValueError):
            result()

    def test_bad_batch(self):
        self.batch()
        for file, old, new in [("batch.log", "load 3 ", "load 3.01 "),
                               ("batch.log", "batch end", "unfinished"),
                               ("batch.log", "client exit 0", "client exit 1"),
                               ("batch.log", "b2 (warm)", "a2 (warm)"),
                               ("a2.arm.json", "a" * 64, "c" * 64),
                               ("b1_s2.jsonl", "b1_s2", "b1_s1"),
                               ("b1_s2.jsonl", "9300", "9301"),
                               ("b1_s2.jsonl", '"turn": 0', '"turn": 1'),
                               ("b1_s2.jsonl", "tool_calls", "length"),
                               ("b1_s2.jsonl", "u100", "u101"),
                               ("b1_s2.jsonl", "u2", "u9"),
                               ("b1_s2.jsonl", "4000", "4001"),
                               ("b1_s2.jsonl", '"gen": 3', '"gen": 2'),
                               ("b1_s2.jsonl", "1.0", "2.0"),
                               ("b1_s2.jsonl", '"decode": 7', '"decode": NaN')]:
            with self.subTest(file=file, field=old):
                path = self.root / file
                data = path.read_text()
                path.write_text(data.replace(old, new))
                with self.assertRaises(ValueError):
                    compare(self.root, 2)
                path.write_text(data)
        (self.root / "a2_s2.jsonl").unlink()
        with self.assertRaises(ValueError):
            compare(self.root, 2)


if __name__ == "__main__":
    unittest.main()
