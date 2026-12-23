"""Optional local Pi end-to-end check for agent_replay.sh (PI_TOOL_LOOP=1).

Run the installed Pi CLI with a fresh agent directory, only the deterministic
next_page tool, and no credentials. Each server runs one three-page task after
the synthetic session. Measure process launch through exit, including tools.
"""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

MODEL = "qwen4-35b-a3b"
TOOL = Path(__file__).with_name("pi_next_page.ts").resolve()
SYSTEM = ("You are a test report reader. Use next_page once per turn until you have read all three pages. "
          "Never invent results. Do not explain your actions.")
TASK = ("Read all 3 pages of the report by calling next_page three times in sequence, once per turn. "
        "Then reply with the three codes in order, separated by spaces. No other words.")


def validate(events):
    if not events or events[-1]["type"] != "agent_settled" or events[-1]["aborted"]:
        raise ValueError("Pi did not finish")
    messages = [e["message"] for e in events if e["type"] == "message_end"]
    replies = [m for m in messages if m["role"] == "assistant"]
    if [m["stopReason"] for m in replies] != ["toolUse"] * 3 + ["stop"]:
        raise ValueError("expected three Pi tool turns and a complete reply")
    tools = [e for e in events if e["type"] == "tool_execution_end"]
    if len(tools) != 3 or any(t["isError"] or t["toolName"] != "next_page" or t["result"]["details"]["page"] != i
                              for i, t in enumerate(tools, 1)):
        raise ValueError("unexpected Pi tool results")
    answer = "".join(p["text"] for p in replies[-1]["content"] if p["type"] == "text").strip()
    if answer != "maple river stone":
        raise ValueError(f"unexpected Pi answer {answer!r}")
    return replies


def run(port, log, out):
    # Use the same cwd on every arm. Pi includes it in the prompt.
    config = {"providers": {"maavo-test": {"api": "openai-completions",
              "baseUrl": f"http://127.0.0.1:{port}/v1", "apiKey": "local-test",
              "models": [{"id": MODEL, "contextWindow": 131344, "maxTokens": 256, "reasoning": False,
                          "samplingParams": {"temperature": 0, "seed": 9400, "chat_template_kwargs": {"enable_thinking": False}},
                          "compat": {"supportsDeveloperRole": False, "supportsStore": False, "supportsUsageInStreaming": True}}]}}}
    parse = runpy.run_path(str(TOOL.with_name("agent_replay.py")))["parse_server_log"]
    offset = log.stat().st_size
    with tempfile.TemporaryDirectory() as home:
        (Path(home) / "models.json").write_text(json.dumps(config))
        # Managed Pi looks under HOME for its bundled Node. Keep it on PATH
        # while isolating the benchmark from the user's session and auth files.
        node = Path.home() / ".local/share/pi-node/current/bin"
        env = dict(HOME=home, PI_CODING_AGENT_DIR=home, PATH=str(node) + os.pathsep + os.environ["PATH"])
        args = ["pi", "--offline", "--provider", "maavo-test", "--model", MODEL, "--mode", "json", "-p",
                "--no-session", "--no-mcp", "--no-extensions", "--no-skills", "--no-themes", "--no-prompt-templates",
                "--no-context-files", "--no-approve", "--thinking", "off", "--tools", "next_page", "-e", str(TOOL),
                "--system-prompt", SYSTEM, TASK]
        start = time.monotonic_ns()
        result = subprocess.run(args, cwd=out.parent, env=env, stdout=subprocess.PIPE, text=True, timeout=60, check=True)
        wall = time.monotonic_ns() - start
    events = [json.loads(line) for line in result.stdout.splitlines()]
    replies = validate(events)
    requests, times = parse(log, offset)
    if len(requests) != 4 or requests.keys() != times.keys():
        raise ValueError("expected four matching server requests")
    turns = []
    for msg, (key, req) in zip(replies, requests.items()):
        t = times[key]
        if msg["usage"]["output"] != req["gen"] or msg["usage"]["cacheRead"] != req["reused"]:
            raise ValueError("Pi and Maavo token counts differ")
        turns.append({**req, **{k: t[k] for k in ("prompt_hash", "generated_hash", "pf_scratch_bytes", "dec_rounds", "req_total")}})
    out.write_text(json.dumps({"wall_ns": wall, "answer": "maple river stone", "turns": turns}, indent=2) + "\n")


if __name__ == "__main__":
    try:
        run(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"unavailable: {exc}")
