#!/usr/bin/env python3
"""M5.1 prep: token id files for the MTP study.
usage: m5_1_prep.py <maavo-tokenize> <model.gguf> <outdir> [tf_tokens=2100]
 gen sets : chat/code/math prompts of bench/prompts (chat template, llama.cpp defaults: thinking on) and the three
            multilingual chat prompts of bench/mtp_study/prompts
 tf sets  : first tf_tokens tokens of every bench/corpus text file (raw text, no template, no escape processing)
"""
import json, subprocess, sys, os, glob, re
tok, model, out = sys.argv[1:4]
n_tf = int(sys.argv[4]) if len(sys.argv) > 4 else 2100
os.makedirs(out, exist_ok=True)

def ids_of(args):
    r = subprocess.run([tok, "-m", model, "--ids"] + args, capture_output=True, text=True, check=True)
    m = re.search(r"\[([0-9, ]+)\]", r.stdout)
    return [int(x) for x in m.group(1).split(",")]

def write(name, ids):
    with open(os.path.join(out, name + ".ids"), "w") as f:
        f.write(" ".join(map(str, ids)) + "\n")
    print(name, len(ids))

groups = {
    "chat": sorted(glob.glob("bench/prompts/chat_*.txt")),
    "code": sorted(glob.glob("bench/prompts/code_*.txt")),
    "math": sorted(glob.glob("bench/prompts/math_*.txt")),
    "ml":   sorted(glob.glob("bench/mtp_study/prompts/ml_*.txt")),
}
for g, files in groups.items():
    for p in files:
        text = open(p, encoding="utf-8").read()
        conv = os.path.join(out, "conv_tmp.json")
        json.dump({"messages": [{"role": "user", "content": text}]}, open(conv, "w"), ensure_ascii=False)
        write("gen_" + os.path.basename(p)[:-4], ids_of(["--chat", conv]))
        os.remove(conv)
for p in sorted(glob.glob("bench/corpus/*.txt")):
    b = os.path.basename(p)[:-4]
    if b == "parity_all":
        continue
    ids = ids_of(["-f", p, "--no-escape"])
    print(b, "full file tokens:", len(ids))
    write("tf_" + b, ids[:n_tf])
