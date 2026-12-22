"""M12.1: table of m121_models.sh. A: regular file, B: abliterated file. The two runs of a prompt are averaged first; 95 % t interval over prompts."""
import json, statistics as S, sys
R = {}
for t in ("1A", "2B", "3B", "4A"):
    for line in open(f"{sys.argv[1]}/{t}.jsonl"):
        d = json.loads(line)
        m, n = d["maavo"], d["usage"]["completion_tokens"]
        p = d["usage"]["prompt_tokens"] - m["prompt_tokens_reused"]
        R.setdefault(d["prompt"], {}).setdefault(t[1], []).append(((n - 1) * 1000 / m["decode_ms"], p * 1000 / m["prefill_ms"], p, n))
diff = []
for k, v in R.items():
    a, b, pa, pb = (S.mean(x[i] for x in v[c]) for i, c in ((0, "A"), (0, "B"), (1, "A"), (1, "B")))
    diff.append(100 * (b / a - 1))
    print(f"{k}: decode A {a:.3f} B {b:.3f} tok/s, {diff[-1]:+.2f} % | prefill of {[x[2] for x in v['A'] + v['B']]} tokens: A {pa:.1f} B {pb:.1f} tok/s | written {[x[3] for x in v['A'] + v['B']]}")
T = {10: 2.228139}   # two-sided 95 %, by degrees of freedom
h = T[len(diff) - 1] * S.stdev(diff) / len(diff) ** 0.5
print(f"{len(diff)} prompts: {S.mean(diff):+.2f} % [{S.mean(diff) - h:+.2f}, {S.mean(diff) + h:+.2f}]; mean A {S.mean(S.mean(y[0] for y in v['A']) for v in R.values()):.3f} B {S.mean(S.mean(y[0] for y in v['B']) for v in R.values()):.3f} tok/s")
