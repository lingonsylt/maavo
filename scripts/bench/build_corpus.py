#!/usr/bin/env python3
"""Rebuild bench/corpus/* deterministically from public-domain texts and permissively licensed code.

Inputs (not in git, fetched once into ref/deps/corpus_src/):
  pg1342.txt  Pride and Prejudice (J. Austen)      Project Gutenberg, public domain
  pg2229.txt  Faust I (J. W. von Goethe)           Project Gutenberg, public domain
  pg57052.txt Roda rummet (A. Strindberg, 1879)    Project Gutenberg, public domain
  pg24264.txt Hong Lou Meng (Cao Xueqin)           Project Gutenberg, public domain
Code: src/core/*.cpp of this repository (own code) and ref/llama.cpp/gguf-py (MIT, notice kept in the file).
Usage: build_corpus.py [--dry-run]    (the --dry-run only prints what would be written)
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ref" / "deps" / "corpus_src"
OUT = ROOT / "bench" / "corpus"
# target sizes in characters (tuned so the whole corpus is about 40K tokens, see bench/corpus/README.md)
SIZES = {"prose_en": 50000, "code_cpp": 22000, "code_py": 18000, "text_de": 22000, "text_zh": 8500, "text_sv": 19000}


def pg_body(name):
    t = (SRC / name).read_text(encoding="utf-8").replace("\r\n", "\n").lstrip("﻿")
    a = t.find("*** START OF")
    a = t.find("\n", a) + 1
    b = t.find("*** END OF")
    return t[a:b]


def paragraphs(text):
    return [re.sub(r"[ \t]*\n[ \t]*", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def take(paras, limit, sep="\n\n"):
    out, n = [], 0
    for p in paras:
        if n + len(p) > limit:
            break
        out.append(p)
        n += len(p) + len(sep)
    return sep.join(out) + "\n"


def prose_en():
    t = pg_body("pg1342.txt")
    t = t[t.find("It is a truth universally acknowledged"):]
    paras = [p for p in paragraphs(t) if not re.fullmatch(r"(Chapter [IVXL]+\.?|\[Illustration[^\]]*\])", p)]
    return take(paras, SIZES["prose_en"])


def text_sv():
    t = pg_body("pg57052.txt")
    i = t.find("Det var en afton")
    if i < 0:
        i = t.find("Kapitel 1")
    paras = paragraphs(t[i:] if i >= 0 else t)
    return take(paras, SIZES["text_sv"])


def text_de():
    t = pg_body("pg2229.txt")
    i = t.find("Ihr naht euch wieder")   # skip the table of contents
    t = "Zueignung\n\n" + t[i:]
    # keep the verse line breaks, collapse runs of blank lines
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    return t[: SIZES["text_de"]].rsplit("\n\n", 1)[0] + "\n"


def text_zh():
    t = pg_body("pg24264.txt")
    i = t.find("此開卷第一回也")
    if i < 0:
        i = t.find("第一回")
    t = t[i:]
    paras = [re.sub(r"\s+", "", p) for p in re.split(r"\n\s*\n", t) if p.strip()]
    out, n = [], 0
    for p in paras:
        if n + len(p) > SIZES["text_zh"]:
            break
        out.append(p)
        n += len(p)
    return "\n\n".join(out) + "\n"


def code_cpp():
    files = ["stats.cpp", "parsers.cpp", "json.cpp", "profile_id.cpp", "io_policy.cpp", "probe_logic.cpp", "sysfs.cpp", "gpu_info.cpp"]
    out, n = [], 0
    for f in files:
        s = (ROOT / "src" / "core" / f).read_text(encoding="utf-8")
        block = "// ===== %s =====\n%s\n" % (f, s)
        if n + len(block) > SIZES["code_cpp"]:
            block = block[: SIZES["code_cpp"] - n].rsplit("\n", 1)[0] + "\n"
            out.append(block)
            break
        out.append(block)
        n += len(block)
    return "".join(out)


def code_py():
    base = ROOT / "ref" / "llama.cpp" / "gguf-py" / "gguf"
    hdr = "# Source: llama.cpp gguf-py (MIT License, Copyright (c) 2023-2026 The ggml authors). Excerpt used as a test corpus.\n"
    out, n = [hdr], len(hdr)
    for f in ["gguf_reader.py", "quants.py"]:
        s = (base / f).read_text(encoding="utf-8")
        block = "# ===== %s =====\n%s\n" % (f, s)
        if n + len(block) > SIZES["code_py"]:
            block = block[: SIZES["code_py"] - n].rsplit("\n", 1)[0] + "\n"
            out.append(block)
            break
        out.append(block)
        n += len(block)
    return "".join(out)


BUILDERS = {"prose_en": prose_en, "code_cpp": code_cpp, "code_py": code_py, "text_de": text_de, "text_zh": text_zh, "text_sv": text_sv}


def main():
    dry = "--dry-run" in sys.argv
    parts, manifest, off = [], ["name\tbyte_offset\tbytes\tsha256"], 0
    for name, fn in BUILDERS.items():
        s = fn()
        b = s.encode("utf-8")
        print("%-10s %7d chars %7d bytes sha256=%s%s" % (name, len(s), len(b), hashlib.sha256(b).hexdigest()[:16], "  (dry run, not written)" if dry else ""))
        manifest.append("%s\t%d\t%d\t%s" % (name, off, len(b), hashlib.sha256(b).hexdigest()))
        parts.append(b)
        off += len(b)
        if not dry:
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / (name + ".txt")).write_bytes(b)
    allb = b"".join(parts)          # parity_all.txt = the six files back to back (each ends with a newline)
    manifest.append("parity_all\t0\t%d\t%s" % (len(allb), hashlib.sha256(allb).hexdigest()))
    print("parity_all %d bytes sha256=%s" % (len(allb), hashlib.sha256(allb).hexdigest()[:16]))
    if not dry:
        (OUT / "parity_all.txt").write_bytes(allb)
        (OUT / "MANIFEST.tsv").write_text("\n".join(manifest) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
