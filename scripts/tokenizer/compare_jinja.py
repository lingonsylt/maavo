#!/usr/bin/env python3
"""The second opinion of run_chat_fuzz.sh: renders with the real Jinja2 every conversation on which our output differs from llama.cpp's.

  compare_jinja.py MODEL.gguf WORKDIR [--bos TEXT] [--turn TEXT]

WORKDIR is the third argument of run_chat_fuzz.sh. llama.cpp has its own Jinja, which departs from Jinja2 in places (key order of dictsort, small floats).
Conversations that we refuse are counted, not judged. Exit code 0: all others equal Jinja2. Needs the Python package jinja2.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from model_gate import read_gguf  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("workdir")
    p.add_argument("--bos", default="", help="the text of the begin-of-sequence token, when the template writes it")
    p.add_argument("--turn", default="", help="the text that opens a reply, when llama.cpp (and we) add it where the template forgets it")
    a = p.parse_args()
    a.turn = a.turn.replace("\\n", "\n")
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError:
        print("unavailable: the Python package jinja2 is not installed")
        return 3
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(message):
        raise ValueError(message)
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(read_gguf(a.model)[0]["tokenizer.chat_template"])

    def lines(name):
        with open(os.path.join(a.workdir, name), encoding="utf-8") as f:
            return f.read().split("\n")[:-1]
    ours_all, ref_all, bos = lines("mine.txt"), lines("ref.txt"), a.bos.encode()
    differ = refused = equal = 0
    for i, (line, ours, ref) in enumerate(zip(lines("c.jsonl"), ours_all, ref_all, strict=True)):
        if ours == ref:
            continue
        if ours == "ERROR":
            refused += 1
            continue
        ours = bytes.fromhex(ours).removeprefix(bos)
        if ref != "ERROR" and ours == bytes.fromhex(ref).removeprefix(bos):
            continue
        differ += 1
        q = json.loads(line)
        messages = [dict(m, role="system") if m["role"] == "developer" else dict(m) for m in q["messages"]]
        for m in messages:
            if m.get("tool_calls"):
                m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"])) for c in m["tool_calls"]]
        tools = [{"type": "function", "function": {"name": t["function"]["name"], "description": t["function"].get("description", ""), "parameters": t["function"].get("parameters", {})}} for t in q.get("tools", [])]
        jinja = template.render(messages=messages, tools=tools or None, add_generation_prompt=q.get("add_generation_prompt", True), bos_token=a.bos,
                                enable_thinking=bool(q.get("enable_thinking", True)), preserve_thinking=bool(q.get("preserve_thinking"))).encode().removeprefix(bos)
        if ours == jinja or (a.turn and ours == jinja + a.turn.encode()):
            equal += 1
        elif differ - equal <= 4:
            at = next((k for k in range(min(len(ours), len(jinja))) if ours[k] != jinja[k]), min(len(ours), len(jinja)))
            print("%d: ours  %r\n%s jinja %r" % (i, ours[max(0, at - 60):at + 80], " " * len(str(i + 1)), jinja[max(0, at - 60):at + 80]))
    print("%d conversations differ from llama.cpp, %d of them equal Jinja2; %d refused by us only" % (differ, equal, refused))
    return 0 if differ == equal else 1


if __name__ == "__main__":
    sys.exit(main())
