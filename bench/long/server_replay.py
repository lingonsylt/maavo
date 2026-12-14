#!/usr/bin/env python3
"""M7.1 agentic replay against maavo-server (OpenAI /v1/chat/completions, greedy, non-stream): a coding-agent style transcript
(system context, user task, then assistant tool_calls + tool results from the corpus). Usage: server_replay.py PORT OUT.json [TURNS] [TOOL_CHARS] [SYS_CHARS]"""
import sys, json, time, urllib.request
port, out = sys.argv[1], sys.argv[2]
turns = int(sys.argv[3]) if len(sys.argv) > 3 else 5
tool_chars = int(sys.argv[4]) if len(sys.argv) > 4 else 12000
sys_chars = int(sys.argv[5]) if len(sys.argv) > 5 else 6000
text = open("bench/long/long_corpus.txt", encoding="utf-8").read()
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a part of a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
msgs = [{"role": "system", "content": "You are a coding agent. Project context follows.\n\n" + text[:sys_chars]},
        {"role": "user", "content": "Read the project notes file by file and report every measured number you find."}]
rows = []
for t in range(turns):
    if t > 0:
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "call_%d" % t, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "notes_%d.md" % t})}}]})
        msgs.append({"role": "tool", "tool_call_id": "call_%d" % t, "content": text[sys_chars + (t - 1) * tool_chars: sys_chars + t * tool_chars]})
    body = {"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 48, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    j = json.loads(urllib.request.urlopen(req, timeout=900).read())
    dt = time.time() - t0
    ch = j["choices"][0]
    rows.append({"turn": t + 1, "total_s": round(dt, 3), "usage": j.get("usage"), "maavo": j.get("maavo"), "finish": ch.get("finish_reason"),
                 "content": ch["message"].get("content"), "reasoning": ch["message"].get("reasoning_content"), "tool_calls": ch["message"].get("tool_calls")})
    print(json.dumps({k: rows[-1][k] for k in ("turn", "total_s", "usage", "maavo", "finish")}), flush=True)
json.dump(rows, open(out, "w"), indent=1)
