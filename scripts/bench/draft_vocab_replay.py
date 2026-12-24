#!/usr/bin/env python3
"""Long-reply sessions on varied public text, for draft vocabulary work (task V7).

Drives a running maavo-server through sessions of about 15K to 40K tokens. Every session has its own project: a system prompt built from that project's files,
a task, then per turn the reply of the model and one more file as the tool result (chosen by the seeded RNG, not by what the model asked for).
The projects are public files of this machine; `split()` divides the files of each project into "fit" (may be used to rank a vocabulary) and "eval" (may not).

  draft_vocab_replay.py --url URL --sessions llama:1,ui:2 --out F.jsonl [--split eval] [--temperature 0] [--server-log LOG] [--save-conv DIR]

A session "prompt:FILE" is one turn with FILE as the user message (bench/prompts).
--save-conv writes the whole conversation of each session as <id>.json (the --chat format of maavo-tokenize).
Project "maavo" is this repository; it is never part of "fit".
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_replay as ar   # noqa: E402

REPO = ar.REPO
# ref/ is not in git: a worktree uses the copy of the main checkout
LLAMA = os.path.join(os.path.dirname(os.path.realpath(subprocess.run(["git", "-C", REPO, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                                                    capture_output=True, text=True, check=True).stdout.strip())), "ref/llama.cpp")
PY = "/usr/lib/python3.14"

# project: (globs, tools offered, tasks)
CODE_TASKS = [
    "Review the code below for correctness and design. Read more files with the tools when you need them. Explain each finding in detail, with the lines that matter and a proposed patch.",
    "Write tests for the most error-prone functions of this code. Explain why you chose them, read what you need with the tools, then write the full test code.",
    "Document how this code works for a new developer: data structures, control flow, error handling, and one worked example. Read further files with the tools first when something is unclear.",
    "Find duplicated or needlessly complex logic in this code and refactor it. Show the complete new version of every function you change and explain the risk of each change.",
]
TEXT_TASKS = {
    "de": ["Erkläre den folgenden Text ausführlich für Einsteiger, mit eigenen Beispielen.", "Fasse den Text zusammen und nenne danach fünf typische Fehler bei der Anwendung und wie man sie vermeidet."],
    "sv": ["Förklara texten utförligt för en nybörjare, med egna exempel.", "Sammanfatta texten och beskriv sedan fem vanliga misstag och hur man undviker dem."],
    "fr": ["Explique ce texte en détail pour un débutant, avec tes propres exemples.", "Résume le texte puis décris cinq erreurs fréquentes et comment les éviter."],
    "en": ["Explain this text in detail for a beginner, with your own examples.", "Summarize the text, then describe five common mistakes when using this and how to avoid them."],
}
PROJECTS = {
    "maavo": ([REPO + "/src/**/*.cpp", REPO + "/src/**/*.h", REPO + "/docs/reports/*.md", REPO + "/scripts/**/*.py"], True, CODE_TASKS),
    "llama": ([LLAMA + "/src/**/*.cpp", LLAMA + "/common/*.cpp", LLAMA + "/common/*.h", LLAMA + "/tools/**/*.cpp", LLAMA + "/ggml/src/*.c*"], True, CODE_TASKS),
    "ui": ([LLAMA + "/ui/apps/**/*.ts", LLAMA + "/ui/apps/**/*.svelte", LLAMA + "/ui/lib/**/*.ts", LLAMA + "/ui/lib/**/*.svelte"], True, CODE_TASKS),
    "py": ([PY + "/*.py"] + [PY + f"/{d}/**/*.py" for d in ("asyncio", "email", "http", "json", "logging", "unittest", "concurrent", "importlib", "multiprocessing", "urllib", "xml", "tkinter")], True, CODE_TASKS),
    "lua": (["/usr/share/wireplumber/scripts/**/*.lua", "/usr/share/luajit-2.1/jit/*.lua"], True, CODE_TASKS),
    "sh": (["/usr/share/bash-completion/completions/*", "/usr/share/makepkg/**/*.sh", "/usr/share/cachyos-zsh-config/*"], True, CODE_TASKS),
    "de": (["/usr/share/man/de/man[1578]/*.gz"], False, TEXT_TASKS["de"]),
    "sv": (["/usr/share/man/sv/man[1578]/*.gz"], False, TEXT_TASKS["sv"]),
    "fr": (["/usr/share/man/fr/man[1578]/*.gz"], False, TEXT_TASKS["fr"]),
    "man": (["/usr/share/man/man[1578]/*.gz"], False, TEXT_TASKS["en"]),
}


def split(path):
    """"fit" for 7 of 10 files, "eval" for the others; by the file's own name, so it does not depend on what else is installed."""
    return "fit" if hashlib.sha1(os.path.basename(path).encode()).digest()[0] % 10 < 7 else "eval"


def read_text(path, limit=None):
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "rb") as f:
            t = f.read().decode("utf-8", errors="replace")
        # roff source to plain text: drop macros and font escapes
        out = []
        for ln in t.split("\n"):
            if ln.startswith(('.\\"', "'\\\"", ".TH", ".ie", ".el", ".if", ".de", ".ds", ".nr")):
                continue
            ln = re.sub(r"^\.[A-Za-z]{1,2} ?", "", ln)
            ln = re.sub(r"\\f(\[\w*\]|\(..|.)", "", ln).replace("\\-", "-").replace("\\&", "").replace("\\e", "\\")
            ln = re.sub(r"\\\((lq|rq)", '"', ln)
            ln = re.sub(r"\\s[-+]?\d", "", ln)
            if ln.startswith((".", "\\", "'")):
                continue
            out.append(ln)
        t = re.sub(r"\n{3,}", "\n\n", "\n".join(out))
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            t = f.read()
    return t if limit is None else t[:limit]


def files_of(project, which):
    out = set()
    for g in PROJECTS[project][0]:
        for p in glob.glob(g, recursive=True):
            if os.path.isfile(p) and not os.path.islink(p) and (which == "all" or split(p) == which):
                out.add(p)
    return sorted(out)


class Session:
    def __init__(self, sid, which, sys_tokens, turns):
        if sid.startswith("prompt:"):   # one file as the only user message, one turn
            self.id, self.turns, self.tools = os.path.basename(sid)[:-4], 1, False
            self.messages = [{"role": "user", "content": read_text(os.path.join(REPO, sid[7:])).strip()}]
            return
        proj, n = sid.split(":")
        self.id, self.turns = f"{proj}{n}", turns
        self.rng = random.Random(f"v7-{sid}")
        globs, self.tools, tasks = PROJECTS[proj]
        cand = [p for p in files_of(proj, which) if 2000 <= len(read_text(p)) <= 60000]
        self.rng.shuffle(cand)
        if len(cand) < turns + 2:
            sys.exit(f"unavailable: project {proj} has only {len(cand)} usable {which} files")
        self.cand = cand
        budget = int(sys_tokens * ar.CHARS_PER_TOKEN)
        head = ("You are a coding agent. You have tools to read files, search and run commands. Work step by step. Some files of the project follow.\n" if self.tools
                else "You are a careful technical writer. The reference text follows.\n")
        body = f"Session {sid}.\n" + head
        while len(body) < budget and self.cand:
            p = self.cand.pop()
            body += f"\n===== {os.path.basename(p)} =====\n" + read_text(p, min(24000, budget - len(body)))
        self.messages = [{"role": "system", "content": body}, {"role": "user", "content": tasks[int(n) % len(tasks)]}]
        self.tasks = tasks

    def next_input(self, reply, tool_chars):
        p = self.cand.pop() if self.cand else None
        text = f"===== {os.path.basename(p)} =====\n" + read_text(p, tool_chars) if p else "(no more files)"
        calls = reply.get("tool_calls") or []
        if calls:
            for i, c in enumerate(calls):
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": text if i == 0 else "ok"})
        else:
            self.messages.append({"role": "user", "content": text + "\n\n" + self.rng.choice(self.tasks)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--split", choices=["eval", "fit", "all"], default="eval")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--sys-tokens", type=int, default=16000)
    ap.add_argument("--tool-chars", type=int, default=14000)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--temperature", type=float, help="default: send nothing (the server's defaults)")
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--server-log")
    ap.add_argument("--save-conv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    log0 = os.path.getsize(a.server_log) if a.server_log else 0
    recs = []
    for sid in a.sessions.split(","):
        s = Session(sid, a.split if not sid.startswith("maavo") else "all", a.sys_tokens, a.turns)
        for t in range(s.turns):
            body = {"model": "auto", "messages": s.messages, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": a.max_tokens, "seed": a.seed + t}
            if s.tools:
                body["tools"] = ar.TOOLS
            if a.temperature is not None:
                body["temperature"] = a.temperature
            r = ar.stream_chat(a.url, body, a.timeout, None)
            msg = {"role": "assistant", "content": r["content"] or ""}
            if r["reasoning"]:
                msg["reasoning_content"] = r["reasoning"]
            if r["tool_calls"]:
                msg["tool_calls"] = [{"id": c["id"] or f"call_{t}_{i}", "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                     for i, c in enumerate(r["tool_calls"])]
            s.messages.append(msg)
            recs.append({"session": s.id, "turn": t, "seed": a.seed + t, "temperature": a.temperature, "finish": r["finish"], "usage": r["usage"], "ttft_s": r["ttft_s"], "wall_s": r["wall_s"],
                         "content": r["content"], "reasoning": r["reasoning"], "tool_calls": r["tool_calls"]})
            print(f"{s.id} turn {t}: prompt {r['usage']['prompt_tokens']} gen {r['usage']['completion_tokens']} wall {r['wall_s']:.2f} s {r['finish']}", flush=True)
            if t + 1 < s.turns:
                s.next_input(msg, a.tool_chars)
        if a.save_conv:
            os.makedirs(a.save_conv, exist_ok=True)
            with open(os.path.join(a.save_conv, s.id + ".json"), "w") as f:
                json.dump({"messages": s.messages, "tools": ar.TOOLS if s.tools else [], "add_generation_prompt": False}, f, ensure_ascii=False)
    if a.server_log:
        time.sleep(0.5)
        reqs, tim = ar.parse_server_log(a.server_log, log0)
        ids = sorted(reqs)
        if len(ids) != len(recs) or any(i not in tim for i in ids):
            sys.exit("unavailable: the server log does not match the replay")
        for r, i in zip(recs, ids):
            r["server"], r["timing"] = reqs[i], tim[i]
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
