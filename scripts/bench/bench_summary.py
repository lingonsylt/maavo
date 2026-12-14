#!/usr/bin/env python3
"""Helpers for llama-bench JSON output (stdlib only).

  bench_summary.py extract <json> <n_prompt> <n_gen>   -> "<pp_ts>\t<tg_ts>" medians (NA if absent)
  bench_summary.py table <json> [<json> ...]            -> markdown table (median, min, max, n)
  bench_summary.py bjsonl <jsonl> <pp>                  -> "<speed_pp>\t<speed_tg>" of the llama-batched-bench line with that pp
  bench_summary.py bsummary <jsonl> [<jsonl> ...]       -> markdown table over repetitions (grouped by pp), llama-batched-bench
"""
import json
import statistics
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        txt = f.read()
    # llama-bench may print log lines before the JSON array when stdout is shared; take the array.
    start = txt.find("[")
    return json.loads(txt[start:]) if start >= 0 else []


def kind(row):
    if row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
        return "tg%d" % row["n_gen"]
    if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
        return "pp%d" % row["n_prompt"]
    return "pp%d+tg%d" % (row.get("n_prompt", 0), row.get("n_gen", 0))


def med(row):
    s = row.get("samples_ts") or []
    return statistics.median(s) if s else float("nan")


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    if argv[1] == "extract":
        rows = load(argv[2])
        npp, ntg = int(argv[3]), int(argv[4])
        pp = [med(r) for r in rows if r.get("n_prompt") == npp and r.get("n_gen") == 0]
        tg = [med(r) for r in rows if r.get("n_gen") == ntg and r.get("n_prompt") == 0]
        print("%s\t%s" % (("%.2f" % pp[0]) if pp else "NA", ("%.2f" % tg[0]) if tg else "NA"))
        return 0
    if argv[1] == "table":
        print("| file | test | depth | median t/s | min | max | stddev | n |")
        print("|---|---|---|---|---|---|---|---|")
        for path in argv[2:]:
            try:
                rows = load(path)
            except (OSError, ValueError) as e:
                print("| %s | unavailable: %s | | | | | | |" % (path, e))
                continue
            for r in rows:
                s = r.get("samples_ts") or []
                print("| %s | %s | %d | %.2f | %.2f | %.2f | %.2f | %d |" % (
                    path.rsplit("/", 1)[-1], kind(r), r.get("n_depth", 0), med(r),
                    min(s) if s else float("nan"), max(s) if s else float("nan"),
                    r.get("stddev_ts", float("nan")), len(s)))
        return 0
    if argv[1] in ("bjsonl", "bsummary"):
        def lines(path):
            out = []
            try:
                for ln in open(path, encoding="utf-8", errors="replace"):
                    ln = ln.strip()
                    if ln.startswith("{") and '"speed_pp"' in ln:
                        out.append(json.loads(ln))
            except (OSError, ValueError):
                pass
            return out
        if argv[1] == "bjsonl":
            hit = [r for r in lines(argv[2]) if r.get("pp") == int(argv[3])]
            print("%s\t%s" % (("%.2f" % hit[0]["speed_pp"]) if hit else "NA", ("%.2f" % hit[0]["speed_tg"]) if hit else "NA"))
            return 0
        groups = {}
        for path in argv[2:]:
            for r in lines(path):
                groups.setdefault(r["pp"], []).append(r)
        print("\n\nfamily B (llama-batched-bench, one process per repetition; tg is decode after a prompt of pp tokens)\n")
        print("| pp | n reps | median pp t/s | min | max | median tg t/s | min | max |")
        print("|---|---|---|---|---|---|---|---|")
        for pp in sorted(groups):
            g = groups[pp]
            a = [r["speed_pp"] for r in g]
            b = [r["speed_tg"] for r in g]
            print("| %d | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (pp, len(g), statistics.median(a), min(a), max(a), statistics.median(b), min(b), max(b)))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
