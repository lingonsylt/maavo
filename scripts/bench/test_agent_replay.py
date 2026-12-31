"""Client-side replay tests with synthetic HTTP events and a simulated clock."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import agent_replay as replay
else:
    import agent_replay as replay


class SystemPromptTest(unittest.TestCase):
    def test_all_project_documents_are_available(self):
        prompt = replay.build_system(1_000_000)
        for path in replay.DOC_FILES:
            with self.subTest(path=path):
                self.assertIn(f"===== {path} =====", prompt)

    def test_missing_document_is_reported(self):
        with patch.object(replay, "DOC_FILES", ["missing-replay-document.md"]):
            with self.assertRaisesRegex(FileNotFoundError, "missing-replay-document"):
                replay.build_system(1000)


class StreamTest(unittest.TestCase):
    def events(self):
        def event(**values):
            return b"data: " + json.dumps(values).encode() + b"\n\n"

        def delta(**values):
            return event(choices=[{"delta": values}])

        return [delta(role="assistant", content=""), delta(reasoning_content="thought"),
                delta(tool_calls=[{"index": 0, "id": "test", "function": {"name": "read", "arguments": "{"}}]),
                delta(tool_calls=[{"index": 0, "function": {"arguments": "}"}}]),
                event(choices=[{"finish_reason": "tool_calls"}]),
                event(usage={"completion_tokens": 9}), b"data: [DONE]\n\n"]

    def read(self, events):
        chunks = io.BytesIO(b"".join(events))
        resp = SimpleNamespace(status=200, read1=lambda size: chunks.read(1))
        with patch.object(replay.time, "monotonic", side_effect=[11, 12, 13]):
            return replay.read_stream(resp, 10)

    def test_fragmented_tool(self):
        result = self.read(self.events())
        self.assertEqual((result["ttft_s"], result["first_tool_s"], result["wall_s"]), (1, 2, 3))
        self.assertEqual(result["tool_calls"], [{"id": "test", "name": "read", "arguments": "{}"}])

    def test_tool_only_and_text_only(self):
        events = self.events()
        tool = self.read(events[2:])
        self.assertEqual(tool["ttft_s"], tool["first_tool_s"])
        text = self.read([b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n', *events[-2:]])
        self.assertEqual(text["content"], "hi")
        self.assertIsNone(text["first_tool_s"])

    def test_incomplete_stream(self):
        events = self.events()
        for bad in (events[:-1], events[:-2] + events[-1:], events[:-3] + events[-2:],
                    events + events[-1:], events + [b"data: "], [b'data: {"error": {}}\n\n']):
            with self.assertRaises(ValueError):
                self.read(bad)

    def test_image_remains_in_history_once(self):
        args = SimpleNamespace(seed=1, salt="", agent_salt=False, sys_tokens=50, tool_image="data:image/png;base64,test",
                               max_tokens=50, temperature=0, presence_penalty=None, penalty_last_n=None, thinking="server",
                               url="", timeout=1, label="", session_header=False, turns=3, agents=1)
        agent = replay.Agent(args, 0, ["AGENTS.md"])
        with patch.object(replay, "stream_chat", return_value=self.read(self.events())), patch("sys.stdout", io.StringIO()):
            for _ in range(3):
                agent.step(args)
        images = [i for i, msg in enumerate(agent.messages) if isinstance(msg.get("content"), list)]
        self.assertEqual(images, [4])
        self.assertEqual(agent.messages[3]["role"], "tool")
        self.assertEqual(agent.messages[4]["role"], "user")
        self.assertEqual(agent.messages[4]["content"][1]["image_url"]["url"], args.tool_image)
        self.assertIsNone(agent.pending_image)

    def test_only_new_log_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            old = b"[req 1] timing decode=10\n"
            path.write_bytes(old + b"[req 2] timing decode=5\n")
            self.assertEqual(replay.parse_server_log(path, len(old))[1], {2: {"decode": 5}})

    def test_round_zero_is_included_and_counts_must_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            rounds = "".join(f"round P={i} k=3 m=0 nc=1 draft_ms={i} verify_ms=2.5\n" for i in range(9))
            path.write_text(rounds + "[req 1] timing dec_rounds=9\n[req 2] timing dec_rounds=0\n")
            timings = replay.parse_server_log(path, capture_rounds=True)[1]
            self.assertEqual([r["draft_ms"] for r in timings[1]["first_rounds"]], list(range(8)))
            self.assertNotIn("first_rounds", timings[2])
            path.write_text(rounds + "[req 1] timing dec_rounds=8\n")
            with self.assertRaises(ValueError):
                replay.parse_server_log(path, capture_rounds=True)


if __name__ == "__main__":
    unittest.main()
