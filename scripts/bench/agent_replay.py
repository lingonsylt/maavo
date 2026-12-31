#!/usr/bin/env python3
"""Agent-replay benchmark (task M9.3): drives a running maavo-server through a synthetic multi-turn coding-agent session.

The session is built from this repository's own files, so it is the same on every run:
  * a system prompt of about --sys-tokens tokens (agent instructions, tool definitions, project documents);
  * a first user task;
  * then per turn: the assistant reply is sampled by the server (no sampling parameters are sent, so the server's defaults apply:
    the GGUF's T=1.0, top_k 20, top_p 0.95), with a fixed seed per turn (--seed + turn), streamed;
    the reply goes back into the conversation as the server returned it (content, reasoning_content, tool_calls);
    the next message is a tool result: the content of a repository file of 1..8K tokens, chosen by the seeded RNG (not by what the
    model asked for, so that prompt sizes do not depend on the sampled text). A reply with tool calls gets one tool message per call
    (the file goes to the first, "ok" to the rest); a reply without tool calls gets the file as a user message.
The session runs until --turns turns are done (and reports whether the prompt passed --min-final-tokens).

Per turn the client records TTFT (first nonempty text, reasoning or tool delta), first tool delta, wall time through stream EOF,
usage (prompt, cached, completion tokens) and the
generated text. With --server-log the server's "[req N] ..." and "[req N] timing ..." lines are joined per turn (prefill / decode ms,
the full time accounting, page faults per phase). Output: one JSON object per turn in --out (jsonl) and a summary table on stdout.
For a single agent, MAAVO_M95B_ROUNDS=1 on the server adds the first eight draft and verification timings to the record.

Multi-agent mode (task M10.2): --agents N (2..4) runs N such sessions against one server. Agent 0 is the single-agent session above; agent i > 0
gets its own first task and its own tool-result file sequence (RNG seeded with --seed + 7919 * i), and the same system prompt (several instances of
one agent tool share it) unless --agent-salt gives each its own. Turns are interleaved round robin (agent 0 turn 0, agent 1 turn 0, agent 0 turn 1, ...),
or with --concurrent every agent runs in its own thread and sends its next request as soon as its previous one finished (requests then queue in the
server). A turn whose request follows another agent's request in the server is a "switch"; the summary reports TTFT per switch and per agent.

Cold / warm: the page cache of the model files is a property of the machine, not of this client. scripts/bench/agent_replay.sh drops it
(posix_fadvise DONTNEED, no root) before it starts the server for a cold run. --drop-cache FILE... does the same from here (only pages
that no process maps are dropped, so run it before the server starts).
"""
import argparse
import base64
from contextlib import closing
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file of the repository and return its content.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "path relative to the repository root"}},
                                                     "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository for a regular expression; returns matching lines with file and line number.",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository and return its output (stdout and stderr).",
                                      "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "timeout_s": {"type": "integer"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace an exact string in a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                                                     "required": ["path", "old", "new"]}}},
]

SYSTEM_HEAD = """You are a coding agent working in the repository described below. You have tools to read files, search and run commands.
Work step by step: read the code you need, explain what you found briefly, and call a tool whenever you need more information.
Keep answers short; do not repeat file contents back. The project documents follow.
"""

FIRST_TASK = ("Task: review how the server handles prefix reuse between requests and where time goes in a request. "
              "Start by reading src/models/qwen4/server/engine_backend.cpp, then follow the calls into the engine. Report findings as you go.")

# archived copies where the live file changed a lot, so that prompts stay comparable with older results
DOC_FILES = ["AGENTS.md", "docs/RUNBOOK_server.md", "docs/spec/engine_architecture.md", "docs/spec/qwen4exp_bytes_per_token.md",
             "docs/spec/prefill_design.md", "docs/spec/qwen4exp_model.md", "docs/archive/MASTER_PLAN.md"]

# first tasks of agents 1..3 (multi-agent mode): different files, so the tool results and replies diverge
AGENT_TASKS = [
    FIRST_TASK,
    "Task: review the batched prefill: how chunks are scheduled, where the expert slots are lent, and what limits the speed. Start by reading src/models/qwen4/engine/prefill.cpp.",
    "Task: review the expert cache policy and its refill thread. Start by reading src/models/qwen4/engine/expert_cache.h and the cache code it points to.",
    "Task: review the tokenizer and the chat template renderer for correctness. Start by reading src/models/qwen4/chat_template.h.",
]

CHARS_PER_TOKEN = 3.4   # only for choosing file sizes; the server reports the real token counts


def read(path):
    with open(os.path.join(REPO, path), encoding="utf-8", errors="replace") as f:
        return f.read()


def build_system(sys_tokens):
    budget = int(sys_tokens * CHARS_PER_TOKEN)
    out = SYSTEM_HEAD
    for p in DOC_FILES:
        if len(out) >= budget:
            break
        try:
            t = read(p)
        except OSError:
            continue
        t = t[: budget - len(out)]
        out += f"\n\n===== {p} =====\n{t}"
    return out


def candidate_files(lo_tok, hi_tok):
    files = []
    for root in ("src", "tests", "scripts", "docs/reports"):
        for d, _, names in os.walk(os.path.join(REPO, root)):
            for n in sorted(names):
                if not n.endswith((".cpp", ".h", ".hip", ".py", ".sh", ".md")):
                    continue
                p = os.path.relpath(os.path.join(d, n), REPO)
                try:
                    sz = os.path.getsize(os.path.join(REPO, p))
                except OSError:
                    continue
                if lo_tok * CHARS_PER_TOKEN <= sz <= hi_tok * CHARS_PER_TOKEN:
                    files.append(p)
    return sorted(files)


def drop_cache(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def stream_chat(url, body, timeout, session=None):
    u = urllib.parse.urlparse(url)
    hdr = {"Content-Type": "application/json"}
    if session is not None:
        hdr["X-Maavo-Session"] = f"agent{session}"
    with closing(http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)) as conn:
        t0 = time.monotonic()
        conn.request("POST", "/v1/chat/completions", json.dumps(body), hdr)
        return read_stream(conn.getresponse(), t0)


def read_stream(resp, t0):
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {resp.read()[:500]!r}")
    ttft = first_tool = None
    done = False
    content, reasoning = [], []
    calls = {}
    usage = None
    finish = None
    buf = b""
    while True:
        chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            ev, buf = buf.split(b"\n\n", 1)
            for line in ev.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if done:
                    raise ValueError("unexpected SSE data after [DONE]")
                if data == b"[DONE]":
                    done = True
                    continue
                j = json.loads(data)
                if "error" in j:
                    raise ValueError("server returned a streaming error")
                if j.get("usage"):
                    usage = j["usage"]
                for ch in j.get("choices", []):
                    d = ch.get("delta", {})
                    if d.get("tool_calls") and first_tool is None:
                        first_tool = time.monotonic() - t0
                    if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                        ttft = first_tool if first_tool is not None else time.monotonic() - t0
                    if d.get("content"):
                        content.append(d["content"])
                    if d.get("reasoning_content"):
                        reasoning.append(d["reasoning_content"])
                    for tc in d.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                        if tc.get("id"):
                            c["id"] = tc["id"]
                        f = tc.get("function") or {}
                        if f.get("name"):
                            c["name"] += f["name"]
                        if f.get("arguments"):
                            c["arguments"] += f["arguments"]
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
    wall = time.monotonic() - t0
    if not done or not finish or not usage or buf.strip():
        raise ValueError("incomplete chat stream (expected finish, usage and [DONE])")
    return {"ttft_s": ttft, "first_tool_s": first_tool, "wall_s": wall, "content": "".join(content), "reasoning": "".join(reasoning),
            "tool_calls": [calls[k] for k in sorted(calls)], "usage": usage, "finish": finish}


REQ_RE = re.compile(r"^\[req (\d+)\] POST /v1/chat/completions .*prompt=(\d+) \(reused (\d+)\) gen=(\d+).* setup=(\d+)ms prefill=(\d+)ms decode=(\d+)ms .* total=(\d+)ms")
TIM_RE = re.compile(r"^\[req (\d+)\] timing (.*)$")


def parse_server_log(path, offset=0, *, capture_rounds=False):
    reqs, tim = {}, {}
    rounds = []
    if not path or not os.path.exists(path):
        return reqs, tim
    with open(path, errors="replace") as f:
        f.seek(offset)
        for line in f:
            if capture_rounds and line.startswith("M95R "):
                fields = dict(item.split("=", 1) for item in line.split()[1:])
                rounds.append({"k": int(fields["k"]), "draft_ms": float(fields["draft_ms"]),
                               "verify_ms": float(fields["verify_ms"])})
                continue
            m = REQ_RE.match(line)
            if m:
                reqs[int(m.group(1))] = {"prompt": int(m.group(2)), "reused": int(m.group(3)), "gen": int(m.group(4)), "setup_ms": int(m.group(5)),
                                         "prefill_ms": int(m.group(6)), "decode_ms": int(m.group(7)), "total_ms": int(m.group(8))}
                continue
            m = TIM_RE.match(line)
            if m:
                d = {}
                s = m.group(2)
                s = re.sub(r"\(|\)", " ", s)
                for kv in s.split():
                    if "=" in kv:
                        k, v = kv.split("=", 1)
                        try:
                            d[k] = float(v)
                        except ValueError:
                            d[k] = v.strip('"')
                if rounds:
                    if len(rounds) != d.get("dec_rounds"):
                        raise ValueError(f"request {m[1]}: round trace count disagrees with server")
                    d["first_rounds"] = rounds[:8]
                    rounds.clear()
                tim[int(m.group(1))] = d
    if rounds:
        raise ValueError("unmatched round trace at end of server log")
    return reqs, tim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--seed", type=int, default=9300)
    ap.add_argument("--sys-tokens", type=int, default=20000)
    ap.add_argument("--tool-min", type=int, default=1000)
    ap.add_argument("--tool-max", type=int, default=8000)
    ap.add_argument("--tool-image", help="attach a local PNG/JPEG after the first tool result and require a repeat in history (requires vision)")
    ap.add_argument("--max-tokens", type=int, default=512, help="max_tokens per assistant turn")
    ap.add_argument("--temperature", type=float, default=None, help="M9.5: send this temperature (0 = greedy); default: send nothing (server default sampling)")
    ap.add_argument("--presence-penalty", type=float, help="send an explicit presence penalty")
    ap.add_argument("--penalty-last-n", type=int, help="penalty history window (-1 for full history, 0 to disable)")
    ap.add_argument("--thinking", choices=["on", "off", "server"], default="server", help="server: send nothing (the server default)")
    ap.add_argument("--min-final-tokens", type=int, default=60000)
    ap.add_argument("--server-log", help="server stderr log to join per-turn timing from")
    ap.add_argument("--out", required=True, help="jsonl output")
    ap.add_argument("--drop-cache", nargs="*", default=[], help="files whose page cache is dropped before the session")
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--label", default="")
    ap.add_argument("--agents", type=int, default=1, help="M10.2: agents (1..4) interleaved against one server")
    ap.add_argument("--concurrent", action="store_true", help="M10.2: every agent in its own thread (requests overlap and queue)")
    ap.add_argument("--agent-salt", action="store_true", help="M10.2: agents get different system prompts (no shared prefix)")
    ap.add_argument("--session-header", action="store_true", help="M10.2: send X-Maavo-Session: agent<i> (default: the server routes by prefix)")
    ap.add_argument("--salt", default="", help="text put at the very start of the system prompt: a session with another salt shares no prefix with this one "
                                                 "(same token sequence otherwise, so the same engram rows: a warm page cache without prefix reuse)")
    a = ap.parse_args()
    if a.penalty_last_n is not None and a.penalty_last_n < -1:
        ap.error("--penalty-last-n must be >= -1")
    if a.tool_image:
        if a.turns < 3:
            ap.error("--tool-image needs at least 3 turns")
        with open(a.tool_image, "rb") as f:
            data = f.read()
        if data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime = "image/png"
        elif data.startswith(b"\xff\xd8\xff"):
            mime = "image/jpeg"
        else:
            ap.error("--tool-image needs a PNG or JPEG")
        a.tool_image = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")

    if a.drop_cache:
        drop_cache(a.drop_cache)
    if not 1 <= a.agents <= 4:
        sys.exit("--agents must be 1..4")
    files = candidate_files(a.tool_min, a.tool_max)
    if not files:
        sys.exit("no candidate tool-result files")
    log_start = os.path.getsize(a.server_log) if a.server_log and os.path.exists(a.server_log) else 0
    agents = [Agent(a, i, files) for i in range(a.agents)]
    lock = threading.Lock()
    order = []   # (agent, turn) in the order the requests finished

    def one(ag, out):
        rec = ag.step(a)
        with lock:
            order.append(rec)
            out.write(json.dumps(rec) + "\n")
            out.flush()

    with open(a.out, "w") as out:
        if a.concurrent and a.agents > 1:
            def loop(ag):
                for _ in range(a.turns):
                    one(ag, out)
            ths = [threading.Thread(target=loop, args=(ag,)) for ag in agents]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
        else:
            for _ in range(a.turns):
                for ag in agents:
                    one(ag, out)
    turns = order
    if len(turns) != a.turns * a.agents:
        sys.exit("unavailable: incomplete agent replay")
    if a.tool_image and any(ag.pending_image for ag in agents):
        sys.exit("unavailable: expected a tool call followed by at least two requests per agent")
    # join the server log
    if a.server_log:
        time.sleep(0.5)
        # M95R has no request ID, so only join it with a single outstanding request.
        reqs, tim = parse_server_log(a.server_log, log_start, capture_rounds=a.agents == 1)
        ids = sorted(reqs)
        if len(ids) != len(turns) or any(rid not in tim for rid in ids):
            sys.exit("unavailable: server log does not match the replay batch")
        if a.agents == 1:
            for rec, rid in zip(turns, ids):
                rec["server"] = reqs[rid]
                rec["timing"] = tim[rid]
        else:
            # several agents: match each turn to the first unused request with the same prompt and completion token counts (in log order)
            used = set()
            for rec in turns:
                u = rec["usage"] or {}
                for rid in ids:
                    q = reqs[rid]
                    if rid not in used and q["prompt"] == u.get("prompt_tokens") and q["gen"] == u.get("completion_tokens"):
                        used.add(rid)
                        rec["req"] = rid
                        rec["server"] = q
                        rec["timing"] = tim[rid]
                        break
                else:
                    sys.exit("unavailable: cannot match agent response to a server request")
            # switch: the previous request the server handled was another agent's
            by_req = sorted((r for r in turns if "req" in r), key=lambda r: r["req"])
            prev = None
            for r in by_req:
                r["switch"] = prev is not None and prev != r["agent"]
                prev = r["agent"]
        with open(a.out, "w") as out:
            for rec in turns:
                out.write(json.dumps(rec) + "\n")
    for ag in agents:
        own = [r for r in turns if r["agent"] == ag.idx]
        final_prompt = (own[-1]["usage"] or {}).get("prompt_tokens", 0) if own else 0
        print(f"agent {ag.idx}: final prompt {final_prompt} tokens ({'>=' if final_prompt >= a.min_final_tokens else '<'} {a.min_final_tokens})")
        if a.agents > 1:
            print(f"agent {ag.idx}:")
        summarize(own)
    if a.agents > 1:
        summarize_switches(turns)


class Agent:
    def __init__(self, a, idx, files):
        self.idx = idx
        self.files = files
        self.rng = random.Random(a.seed if idx == 0 else a.seed + 7919 * idx)
        salt = a.salt + (f"-a{idx}" if a.agent_salt and idx > 0 else "")
        system = (f"Session {salt}.\n" if salt else "") + build_system(a.sys_tokens)
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": AGENT_TASKS[idx]}]
        self.t = 0
        self.pending_image = a.tool_image

    def step(self, a):
        t = self.t
        body = {"model": "auto", "messages": self.messages, "tools": TOOLS, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": a.max_tokens, "seed": a.seed + t + 100000 * self.idx}
        sampling = {key: getattr(a, key) for key in ("temperature", "presence_penalty", "penalty_last_n")
                    if getattr(a, key) is not None}
        body.update(sampling)
        if a.thinking != "server":
            body["chat_template_kwargs"] = {"enable_thinking": a.thinking == "on"}
        t_send = time.monotonic()
        r = stream_chat(a.url, body, a.timeout, self.idx if a.session_header else None)
        rec = {"label": a.label, "agent": self.idx, "turn": t, "t_send": t_send, "ttft_s": r["ttft_s"], "wall_s": r["wall_s"], "finish": r["finish"], "usage": r["usage"],
               "n_tool_calls": len(r["tool_calls"]), "first_tool_s": r["first_tool_s"], "content": r["content"], "reasoning": r["reasoning"],
               "tool_calls": r["tool_calls"], "sampling": {**sampling, "seed": body["seed"]}}
        u = r["usage"] or {}
        tag = f"agent {self.idx} " if a.agents > 1 else ""
        print(f"{tag}turn {t:2d}: prompt {u.get('prompt_tokens')} cached {(u.get('prompt_tokens_details') or {}).get('cached_tokens')} "
              f"gen {u.get('completion_tokens')} ttft {r['ttft_s'] if r['ttft_s'] is None else round(r['ttft_s'], 3)} s wall {r['wall_s']:.3f} s finish {r['finish']}",
              flush=True)
        # the reply goes back as returned
        am = {"role": "assistant", "content": r["content"] or ""}
        if r["reasoning"]:
            am["reasoning_content"] = r["reasoning"]
        tcs = []
        for i, c in enumerate(r["tool_calls"]):
            tcs.append({"id": c["id"] or f"call_{t}_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}})
        if tcs:
            am["tool_calls"] = tcs
        self.messages.append(am)
        path = self.rng.choice(self.files)
        text = read(path)
        result = f"$ cat {path}\n{text}"
        if tcs:
            for i, tc in enumerate(tcs):
                self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result if i == 0 else "ok"})
            if self.pending_image and r["finish"] == "tool_calls" and t + 2 < a.turns:
                # Pi's OpenAI adapter sends image parts in a user message after all tool results.
                self.messages.append({"role": "user", "content": [
                    {"type": "text", "text": "Attached image(s) from tool result:"},
                    {"type": "image_url", "image_url": {"url": self.pending_image}},
                ]})
                self.pending_image = None
        else:
            self.messages.append({"role": "user", "content": f"Tool output:\n{result}\n\nContinue with the task."})
        rec["next_tool_file"] = path
        self.t += 1
        return rec


def summarize_switches(turns):
    """TTFT of the turns that follow another agent's request (switches) vs the others, with the server's routing fields."""
    hdr = ("req", "agent", "turn", "switch", "prompt", "new", "ttft_s", "prefill_ms", "route", "restore", "park_ms", "unpark_ms", "spill_ms", "spill_rst", "queue_ms")
    print("per request, in server order:")
    print(" ".join(f"{h:>10}" for h in hdr))
    rows = sorted((r for r in turns if "req" in r), key=lambda r: r["req"])
    for r in rows:
        s = r.get("server") or {}
        tm = r.get("timing") or {}
        new = s.get("prompt", 0) - s.get("reused", 0) if s else None
        row = [r["req"], r["agent"], r["turn"], int(r.get("switch", False)), s.get("prompt"), new, None if r["ttft_s"] is None else round(r["ttft_s"], 3),
               None if tm.get("prefill") is None else round(tm["prefill"], 1), tm.get("route"), tm.get("restore"),
               None if tm.get("park_ms") is None else round(tm["park_ms"], 2), None if tm.get("unpark_ms") is None else round(tm["unpark_ms"], 2),
               None if tm.get("spill_ms") is None else round(tm["spill_ms"], 2), None if tm.get("spill_restore_ms") is None else round(tm["spill_restore_ms"], 2),  # M10.6a
               None if tm.get("queue") is None else round(tm["queue"], 1)]
        print(" ".join(f"{str(x):>10}" for x in row))
    for sw in (True, False):
        sel = [r for r in rows if r.get("switch") == sw and r["turn"] > 0 and r["ttft_s"] is not None]
        if not sel:
            continue
        tt = sorted(r["ttft_s"] for r in sel)
        new = [(r["server"]["prompt"] - r["server"]["reused"]) for r in sel]
        print(f"{'switch' if sw else 'no switch'} turns (turn > 0): n {len(sel)}, ttft mean {sum(tt) / len(tt):.3f} s, median {tt[len(tt) // 2]:.3f} s, max {tt[-1]:.3f} s, "
              f"new tokens mean {sum(new) / len(new):.0f}")


def summarize(turns):
    hdr = ("turn", "prompt", "new", "gen", "ttft_s", "prefill_ms", "pf_tok/s", "decode_ms", "dec_tok/s", "outside_ms", "restore", "majflt")
    print(" ".join(f"{h:>10}" for h in hdr))
    for r in turns:
        s = r.get("server") or {}
        tm = r.get("timing") or {}
        new = s.get("prompt", 0) - s.get("reused", 0) if s else None
        pf = tm.get("prefill", s.get("prefill_ms"))   # the timing line has the unrounded values
        dec = tm.get("decode", s.get("decode_ms"))
        outside = tm.get("req_total", 0) - tm.get("prefill", 0) - tm.get("decode", 0) if tm else None
        maj = sum(v for k, v in tm.items() if k.endswith("_majflt") and k in ("setup_majflt", "prefill_majflt", "decode_majflt", "end_majflt")) if tm else None
        row = [r["turn"], s.get("prompt"), new, s.get("gen"), None if r["ttft_s"] is None else round(r["ttft_s"], 3), None if pf is None else round(pf, 1),
               round(new * 1000.0 / pf, 1) if pf and new else None, None if dec is None else round(dec, 1),
               round((s.get("gen", 0) - 1) * 1000.0 / dec, 2) if dec and s.get("gen", 0) > 1 else None,
               None if outside is None else round(outside, 1), tm.get("restore"), None if maj is None else int(maj)]
        print(" ".join(f"{str(x):>10}" for x in row))


if __name__ == "__main__":
    main()
