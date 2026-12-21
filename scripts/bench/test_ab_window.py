"""CPU checks for window replay comparison."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import ab_window
else:
    import ab_window


def fixture():
    rows = []
    for task in ab_window.TASKS:
        for mode in range(2):
            rows.append(f"ids {task} {mode}" + " 1" * 96)
            counts = "1 1 27" if mode else "0 35 0"
            for run in range(3):
                rows.append(f"timed {task} {mode} {run} {10 if run == 0 else 1} 0 0 {counts}")
    return "\n".join(rows)


class WindowReplayTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for tag in ("0A", "0B", "1B", "1A"):
            (self.root / (tag + ".log")).write_text(fixture())

    def test_skip_warmup_and_allow_adaptive_round_changes(self):
        (self.root / "1A.log").write_text(fixture().replace("1 1 27", "3 2 25"))
        with redirect_stdout(io.StringIO()) as out:
            ab_window.summarize(self.root)
        self.assertEqual(out.getvalue().count("tok/s A B 95.0 95.0"), 8)

    def test_reject_incomplete_pair(self):
        (self.root / "0B.log").unlink()
        with self.assertRaisesRegex(ValueError, "complete"):
            ab_window.summarize(self.root)

    def test_reject_invalid_log(self):
        data = fixture()
        for bad in (data.replace("ids chat 0 1 ", "ids chat 0 2 "), data + "\n" + data,
                    data.replace("0 35 0", "1 34 0"), data.replace("1 0 0 0 35", "nan 0 0 0 35"),
                    data.replace("1 1 27", "0 35 0"), data.replace("0 35 0", "0 0 0"),
                    data.rsplit("\n", 1)[0]):
            (self.root / "1B.log").write_text(bad)
            with self.assertRaises(ValueError):
                ab_window.summarize(self.root)


if __name__ == "__main__":
    unittest.main()
