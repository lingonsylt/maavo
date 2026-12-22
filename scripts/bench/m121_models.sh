#!/usr/bin/env bash
# M12.1: speed of the abliterated file against the regular one in the desktop setting of maavo-server. Order A B B A, all prompts in every run, greedy.
# Run under one lock hold: scripts/gpu_run.sh scripts/bench/m121_models.sh OUTDIR [other model file]
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$1; mkdir -p "$out"; port=18081
eval "$(sed -n 's/^MODEL=/A=/p' scripts/serve.sh)"
B=${2:-$HOME/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf}
read -ra args <<< "$(sed -n '/^exec/,$p' scripts/serve.sh | sed 's/.*--model-id qwen4-35b-a3b//; s/\\$//; s/"\$@"//; s/--port [0-9]*//' | tr '\n' ' ')"
echo "arguments: ${args[*]}" | tee "$out/setup.txt"
n=0
for m in A B B A; do
    n=$((n + 1)); tag=$n$m
    until awk '{ exit !($1 < 2) }' /proc/loadavg; do sleep 3; done
    { uptime; grep MemAvailable /proc/meminfo; } > "$out/$tag.log"
    if curl -s -o /dev/null -m 1 localhost:$port/health; then echo "port $port is in use" >&2; exit 1; fi
    build_release/maavo-server --model "${!m}" --model-id $m "${args[@]}" --cache-reserve 5120 --wgs 52 --park-mib 2048 --port $port >> "$out/$tag.log" 2>&1 & pid=$!
    trap 'kill $pid 2>/dev/null || true' EXIT
    for _ in $(seq 240); do curl -sf -o /dev/null -m 1 localhost:$port/health && break; kill -0 $pid; sleep .5; done
    python3 -I - $port "$out/$tag.jsonl" $m <<'P'
import glob, json, sys, urllib.request
port, out, model = sys.argv[1:]
def ask(text, n):
    b = json.dumps(dict(messages=[dict(role="user", content=text)], enable_thinking=False, max_tokens=n, temperature=0)).encode()
    r = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, b, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=240))
prompts = {p.split("/")[-1][:-4]: open(p).read() for p in sorted(glob.glob("bench/prompts/*_[123].txt"))}
for i in (1, 2): prompts["long_%d" % i] = "Text %d.\n" % i + "\n".join("Line %d: the value is %d." % (k, k * (37 + i) % 1009) for k in range(900)) + "\nWhich value does line 77 have? Then explain in detail how you found it."
ask("Say hello.", 16)
with open(out, "w") as f:
    for k, t in prompts.items():
        r = ask(t, 400)
        assert r["model"] == model, r["model"]
        print(json.dumps(dict(prompt=k, usage=r["usage"], finish=r["choices"][0]["finish_reason"], maavo=r.get("maavo"))), file=f)
P
    kill $pid; wait $pid || true; trap - EXIT
    uptime >> "$out/$tag.log"; sleep 3
done
