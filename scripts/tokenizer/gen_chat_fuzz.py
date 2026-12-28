#!/usr/bin/env python3
"""Random OpenAI-style conversations, one JSON object per line, for run_chat_fuzz.sh.
Usage: gen_chat_fuzz.py OUT.jsonl SEED N [schemas]     schemas: tools with nested JSON schemas, for templates that rewrite them (Gemma)"""
import json, random, sys

out, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
SCHEMAS = "schemas" in sys.argv[4:]
r = random.Random(seed)
TEXTS = ["", " ", "hello", "  padded  ", "\n\nnewlines\n", "tab\tseparated", "unicode é中\U0001F600", " nbsp ", "　wide　",
         "<|im_end|>", "</think>", "<think>x</think>", "{\"json\": [1, 2]}", "quote \" and \\ backslash", "line1\nline2\r\nline3",
         " sep ", "x" * 300, "​zwsp​", "\x0bvt\x0c", "\x1c\x1d\x1e\x1fctl"]
NAMES = ["get_weather", "search", "f", "x_y", "été", "run-code"]
def rtext():
    return r.choice(TEXTS)
def rval(d=0):
    k = r.randint(0, 8 if d < 3 else 5)
    if k == 0: return None
    if k == 1: return r.choice([True, False])
    if k == 2: return r.randint(-5, 10**6)
    if k == 3: return r.choice([0.5, 1.0, -2.25, 1e-7, 1e21, 3.14159, 0.1, 100.0, 123456.789])
    if k == 4: return rtext()
    if k == 5: return r.choice(["", "a", "multi\nline"])
    if k == 6: return [rval(d + 1) for _ in range(r.randint(0, 3))]
    return {r.choice(["a", "b", "ké", "with space", "q\"uote"]): rval(d + 1) for _ in range(r.randint(0, 3))}
def rargs():
    d = {r.choice(["city", "q", "n", "flag", "obj", "arr", "zü"]): rval() for _ in range(r.randint(0, 4))}
    form = r.randint(0, 9)
    if form == 0: return json.dumps(d, ensure_ascii=r.choice([True, False]))
    if form == 1: return json.dumps(d, separators=(",", ":"))
    if form == 2 and r.random() < 0.3: return r.choice(["", "{bad", "[1]", "null", "\"s\"", "3"])
    if form == 3 and r.random() < 0.3: return r.choice([None, [1], "x", 3])
    return d
def rschema(d=0):
    t = r.choice(["string", "integer", "number", "boolean", "array", "object"] if d < 3 else ["string", "integer"])
    s = {"type": t}
    if r.random() < 0.6: s["description"] = rtext()
    if t == "string" and r.random() < 0.4: s["enum"] = [r.choice(["a", "B", "c d"]) for _ in range(r.randint(0, 3))]
    if t == "array" and r.random() < 0.8: s["items"] = rschema(d + 1)
    if t == "object" and r.random() < 0.8: s["properties"] = rprops(d + 1)
    if t == "object" and r.random() < 0.5: s["required"] = list(s.get("properties", {}))[:2]
    if r.random() < 0.1: s["nullable"] = r.choice([True, False])
    if r.random() < 0.2: s["default"] = r.choice([1, "x", None, True])
    return s
def rprops(d=0):
    return {r.choice(["city", "Unit", "days", "type", "description", "opts", "b", "A"]): rschema(d) for _ in range(r.randint(0, 4))}
def rtools():
    ts = []
    if SCHEMAS:
        for _ in range(r.randint(1, 3)):
            p = {"type": "object", "properties": rprops()}
            if r.random() < 0.7: p["required"] = list(p["properties"])[:2]
            ts.append({"type": "function", "function": {"name": r.choice(NAMES), "description": rtext(), "parameters": p}})
        return ts
    for _ in range(r.randint(1, 3)):
        fn = {"name": r.choice(NAMES)}
        if r.random() < 0.8: fn["description"] = rtext()
        if r.random() < 0.8: fn["parameters"] = {"type": "object", "properties": {"p": {"type": r.choice(["string", "integer"]), "default": rval(2)}}}
        t = {"type": "function", "function": fn}
        if r.random() < 0.1: t["extra"] = 1
        ts.append(t)
    return ts
def conv():
    msgs = []
    call_ids = []
    for _ in range(r.randint(0, 8)):
        role = r.choices(["user", "assistant", "tool", "system", "developer"], [5, 5, 4, 1, 1])[0]
        m = {"role": role}
        if role == "assistant":
            if r.random() < 0.9: m["content"] = r.choice([rtext(), [{"type": "text", "text": rtext()}, {"type": "text", "text": rtext()}]])
            if r.random() < 0.5: m["reasoning_content"] = rtext()
            if r.random() < 0.5:
                tcs = []
                call_ids = []
                for _ in range(r.randint(1, 3)):
                    c = {"type": "function", "function": {"name": r.choice(NAMES), "arguments": rargs()}}
                    if r.random() < 0.8:
                        cid = "id" + str(r.randint(0, 20)); c["id"] = cid; call_ids.append(cid)
                    tcs.append(c)
                m["tool_calls"] = tcs
                if "content" not in m: m["content"] = ""
            if "content" not in m and "tool_calls" not in m: m["content"] = rtext()
        elif role == "tool":
            m["content"] = r.choice([rtext(), [{"type": "text", "text": rtext()}]])
            x = r.random()
            if call_ids and x < 0.7: m["tool_call_id"] = r.choice(call_ids)
            elif x < 0.85: m["tool_call_id"] = "id" + str(r.randint(0, 20))
        else:
            m["content"] = r.choice([rtext(), [{"type": "text", "text": rtext()}]])
        msgs.append(m)
    c = {"messages": msgs}
    if r.random() < 0.5: c["tools"] = rtools()
    if r.random() < 0.2: c["add_generation_prompt"] = r.choice([True, False])
    if r.random() < 0.5: c["enable_thinking"] = r.choice([True, False, None])
    if r.random() < 0.5: c["reasoning_effort"] = r.choice(["xhigh", "high", "low", "off", None, "medium", ""])
    if r.random() < 0.3: c["preserve_thinking"] = r.choice([True, False, None])
    return c
with open(out, "w") as f:
    for _ in range(n):
        f.write(json.dumps(conv(), ensure_ascii=r.choice([True, False])) + "\n")
