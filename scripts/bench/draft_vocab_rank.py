#!/usr/bin/env python3
"""Builds the draft vocabulary list (config/draft_vocab_agent.i32) from public text on this machine and text the model wrote (task V7).

  draft_vocab_rank.py --tokenizer build/maavo-tokenize --model MODEL.gguf --out LIST.i32 [--replies FILE.jsonl ...] [--v 32768] [--held-out]

Every text type below gives the relative frequency of its tokens; the score of a token is the weighted sum over the types, ties go to the lower id. Only "fit" files are read
(draft_vocab_replay.split: 7 of 10 files, by a hash of the file name); the others are for measuring. This repository's sources and documents are not a source, only its bench/corpus
texts are. --replies: jsonl files of agent_replay.py / draft_vocab_replay.py (reasoning, content, tool call arguments);
each --replies group is one more type, and the groups share the weight --reply-weight.
--prior W adds W * 1 / (id + 1000), normalized to sum 1, to the scores: the tokenizer gives low ids to frequent merges, so this keeps common words that the sources above lack
(everyday prose, mathematics).
--front ID ... puts these ids first. The texts are tokenized without special tokens, so control tokens never get a rank of their own; agent replies use </think>, <tool_call>,
</tool_call> and <|im_end|> all the time.
--held-out prints the coverage of the list on the eval files of every type.
"""
import argparse
import collections
import glob
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import draft_vocab_replay as dv   # noqa: E402

SITE = dv.PY + "/site-packages"
N_VOCAB = 248320
LANGUAGES = {"de", "sv", "fr", "es", "ru", "zh", "ja"}   # weight 0.25 each, the other types 1
SOURCES = {k: v[0] for k, v in dv.PROJECTS.items() if k != "maavo"}
SOURCES.update({
    "site": [SITE + "/*/**/*.py"],
    "inc": ["/usr/include/*.h", "/usr/include/sys/*.h", "/usr/include/linux/*.h", "/usr/include/glib-2.0/**/*.h", "/usr/include/c++/**/*.h", "/usr/include/gtk-4.0/**/*.h", "/usr/include/qt6/QtCore/*.h"],
    "llamadoc": [dv.LLAMA + "/**/*.md", dv.LLAMA + "/**/CMakeLists.txt", dv.LLAMA + "/.github/**/*.yml"],
    "llamapy": [dv.LLAMA + "/conversion/*.py", dv.LLAMA + "/gguf-py/**/*.py", dv.LLAMA + "/scripts/**/*.py", dv.LLAMA + "/tools/**/*.py"],
    "cmake": ["/usr/share/cmake/Modules/**/*.cmake"],
    "perl": ["/usr/share/perl5/**/*.p[lm]"],
    "doc": ["/usr/share/doc/**/*.md", "/usr/share/doc/**/*.txt", "/usr/share/doc/**/README*", "/usr/share/doc/**/*.rst"],
    "html": ["/usr/share/doc/python-pygments/*.html", "/usr/share/doc/fish/**/*.html", "/usr/share/doc/cmake/html/manual/*.html"],
    "cfg": ["/usr/lib/systemd/system/*.service", "/usr/lib/systemd/user/*.service", "/usr/share/applications/*.desktop", "/usr/share/dbus-1/**/*.xml"],
    "rs": ["/usr/lib/modules/*/build/scripts/*.rs", "/usr/lib/modules/*/build/rust/**/*.rs"],
    "es": ["/usr/share/man/%s/man[1578]/*.gz" % x for x in ("es", "pt_BR", "it")],
    "ru": ["/usr/share/man/%s/man[1578]/*.gz" % x for x in ("ru", "uk")],
    "zh": ["/usr/share/man/zh_CN/man[1578]/*.gz"],
    "ja": ["/usr/share/man/ja/man[1578]/*.gz"],
    "corpus": [dv.REPO + "/bench/corpus/*_*.txt"],   # not bench/prompts: those are the benchmark
})


def tokenize(a, texts):
    with tempfile.NamedTemporaryFile("w", suffix=".hex") as t:
        for x in texts:
            t.write(x.encode("utf-8", "replace").hex() + "\n")
        t.flush()
        o = subprocess.run([a.tokenizer, "-m", a.model, "--batch-hex", t.name, "--no-parse-special"], capture_output=True, text=True)
    lines = o.stdout.split("\n")[:-1]
    if o.returncode or len(lines) != len(texts):
        sys.exit("unavailable: tokenizer failed: " + o.stderr[-500:])
    return collections.Counter(int(x) for ln in lines for x in ln.split())


def source_texts(patterns, which, max_chars):
    files = set()
    for g in patterns:
        files.update(p for p in glob.glob(g, recursive=True) if os.path.isfile(p) and not os.path.islink(p))
    files = [p for p in sorted(files) if "parity_all" not in p and "/build-" not in p and dv.split(p) == which]
    random.Random(1).shuffle(files)
    out, n = [], 0
    for p in files:
        if n > max_chars:
            break
        try:
            x = dv.read_text(p, 200000)
        except (OSError, EOFError):
            continue
        if x.strip() and "\0" not in x:
            out.append(x)
            n += len(x)
    return out


def reply_texts(files):
    seen = set()
    for f in files:
        with open(f, errors="replace") as fh:
            for ln in fh:
                r = json.loads(ln)
                parts = [r.get("reasoning") or "", r.get("content") or ""]
                for c in r.get("tool_calls") or []:
                    parts.append(c.get("name") or "")
                    try:
                        args = json.loads(c.get("arguments") or "{}")
                    except ValueError:
                        args = {}
                    parts += [f"{k}\n{v}" for k, v in args.items()] if isinstance(args, dict) else []
                t = "\n".join(p for p in parts if p)
                if len(t) >= 100:
                    seen.add(t)
    return sorted(seen)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--replies", nargs="+", action="append", default=[])
    ap.add_argument("--reply-weight", type=float, default=6)
    ap.add_argument("--prior", type=float, default=0)
    ap.add_argument("--front", type=int, nargs="*", default=[])
    ap.add_argument("--v", type=int, default=32768)
    ap.add_argument("--held-out", action="store_true")
    a = ap.parse_args()
    score, info = collections.defaultdict(float), {}

    def add(name, c, w):
        n = sum(c.values())
        if not n:
            sys.exit(f"unavailable: no text of type {name}")
        info[name] = {"tokens": n, "distinct": len(c), "weight": w}
        for t, k in c.items():
            score[t] += w * k / n

    for name, pats in SOURCES.items():
        add(name, tokenize(a, source_texts(pats, "fit", 6e6)), 0.25 if name in LANGUAGES else 1)
        print(name, info[name], flush=True)
    for i, files in enumerate(a.replies):
        add(f"replies{i}", tokenize(a, reply_texts(files)), a.reply_weight / len(a.replies))
        print(f"replies{i}", info[f"replies{i}"], flush=True)
    ranked = len(score)
    if a.prior > 0:
        z = sum(1 / (t + 1000) for t in range(N_VOCAB))
        for t in range(N_VOCAB):
            score[t] += a.prior / (t + 1000) / z
    order = sorted(score, key=lambda t: (-score[t], t))
    order += [t for t in range(N_VOCAB) if t not in score]
    order = a.front + [t for t in order if t not in set(a.front)]
    with open(a.out, "wb") as f:
        f.write(struct.pack(f"<{a.v}i", *order[:a.v]))
    with open(a.out + ".json", "w") as f:
        json.dump({"entries": a.v, "ranked_ids": ranked, "prior": a.prior, "front": a.front, "types": info, "reply_files": [len(x) for x in a.replies]}, f, indent=1)
    print("ranked ids", ranked, "written", a.v)
    if a.held_out:
        for name, pats in SOURCES.items():
            c = tokenize(a, source_texts(pats, "eval", 2.5e6))
            print(f"held-out {name:9s}", *("V=%d %.4f" % (v, sum(c[t] for t in order[:v]) / max(1, sum(c.values()))) for v in (16384, 32768, 49152, 65536)))


if __name__ == "__main__":
    main()
