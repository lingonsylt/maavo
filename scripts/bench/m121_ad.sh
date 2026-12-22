#!/usr/bin/env bash
# M12.1 checks of the abliterated AD-IQ4_XS file (GPU free): every step under scripts/gpu_run.sh, one step per lock hold (each planned under 15 minutes)
#   for s in open tokens ref0 ref1 kl0 kl1 klt0 klt1 spec_file spec_own; do scripts/gpu_run.sh scripts/bench/m121_ad.sh <build dir> $s; done
#   open       engine open in cache mode, 32 greedy tokens: memory and slot numbers (stderr)
#   tokens     (no GPU, no model) splits the 10 x 4096 parity tokens of the UD oracle file into two id files
#   ref0 ref1  maavo-ref (CPU) on chunks 0-4 / 5-9: writes the F32 oracle of THIS file (about 5 GB each)
#   kl0 kl1    engine, expert cache, batched prefill, against those oracles; klt0 klt1: the same token by token (the window kernel, N = 1)
#   spec_file spec_own   greedy speculative = plain (exactness) and acceptance with the standalone Q4_K MTP file / the model's own Q8_0 block
#   server server_own server_ms   maavo-server on port M121_PORT (18081) with the monitors-mode arguments: default MTP file / own Q8_0 block / --concurrent 2; answers in <step>.answers.txt
#   forward    the per-operation path against maavo-ref, per layer (maavo_gpu_tests ^variant_)
# Env: M121_OUT (bench/results/m12.1), M121_BASE (UD oracle, for its tokens), M121_PROFILE (expert profile), M121_MTP (standalone MTP file)
set -eu
cd "$(dirname "$0")/../.."
B=$1; shift
O=${M121_OUT:-bench/results/m12.1}
mkdir -p "$O"
AD=${MAAVO_AD_MODEL:-$HOME/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf}
BASE=${M121_BASE:-bench/results/m2.3/ref-f32/base.kld}
PROF=${M121_PROFILE:-bench/results/m2.3/expert_profile_iq4xs.bin}
MTPF=${M121_MTP:-$HOME/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf}
CP=(--exec window --coop --experts cache --cache-profile "$PROF")
[ -f "$AD" ] || { echo "unavailable: $AD missing" >&2; exit 1; }
run() {   # tag, command...
  local tag=$1 rc=0; shift
  { echo "start $(date -Is) load $(cat /proc/loadavg)"; grep -E 'MemAvailable|SwapFree' /proc/meminfo; echo "cmd: $*"; } > "$O/$tag.log"
  "$@" >> "$O/$tag.log" 2>&1 || rc=$?
  echo "exit $rc end $(date -Is) load $(cat /proc/loadavg)" >> "$O/$tag.log"
  # maavo-run --kl-base exits with 0 even when the logits are not finite
  if [ "$rc" = 0 ] && grep -qE 'mean KLD +-?nan' "$O/$tag.log"; then echo "$tag: non-finite logits" >&2; return 1; fi
  return "$rc"
}
for s in "$@"; do
  case $s in
    open) run open "$B/maavo-run" --model "$AD" "${CP[@]}" --ctx 4096 --prompt "What is the capital of Sweden? Answer in one sentence." --no-think --n 32 ;;
    tokens) python3 -I - "$BASE" "$O" <<'P'
import struct, sys
f = open(sys.argv[1], "rb")
assert f.read(8) == b"_logits_", "not a kl base file"
n_ctx, n_vocab, n_chunk = struct.unpack("<3i", f.read(12))
assert (n_ctx, n_chunk) == (4096, 10), (n_ctx, n_chunk)
t = f.read(4 * n_ctx * n_chunk)
for k in (0, 1):
    open("%s/tokens_%d.i32" % (sys.argv[2], k), "wb").write(t[k * 5 * n_ctx * 4:(k + 1) * 5 * n_ctx * 4])
print("tokens: 2 x 5 chunks of", n_ctx, "from", sys.argv[1])
P
      ;;
    ref0|ref1) k=${s#ref}; run "$s" "$B/maavo-ref" --model "$AD" --tokens "$O/tokens_$k.i32" --ctx 4096 --write-base "$O/oracle_ad_$k.kld" --report "$O/$s.json" ;;
    kl0|kl1) k=${s#kl}; run "$s" "$B/maavo-run" --model "$AD" "${CP[@]}" --ctx 4096 --prefill batched --kl-base "$O/oracle_ad_$k.kld" --report "$O/$s.json" ;;
    klt0|klt1) k=${s#klt}; run "$s" "$B/maavo-run" --model "$AD" "${CP[@]}" --ctx 4096 --prefill teacher --kl-base "$O/oracle_ad_$k.kld" --report "$O/$s.json" ;;
    spec_file|spec_own)
      m=(); [ "$s" = spec_file ] && m=(--mtp-file "$MTPF")
      for p in chat_1 code_1 math_1; do
        run "${s}_$p" "$B/maavo-run" --model "$AD" "${CP[@]}" --prompt "$(cat bench/prompts/$p.txt)" --spec 1,2,3,a --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 "${m[@]}" --n 256 --runs 1 --quiet
      done ;;
    server|server_ms|server_own)
      x=(); [ "$s" = server_ms ] && x=(--concurrent 2); [ "$s" = server_own ] && x=(--no-mtp-file)
      port=${M121_PORT:-18081}; log=$O/$s.log
      { echo "start $(date -Is) load $(cat /proc/loadavg)"; grep MemAvailable /proc/meminfo; } > "$log"
      "$B/maavo-server" --model "$AD" --model-id qwen4-35b-a3b-uncensored "${CP[@]}" --ctx 131344 --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 \
        --prefix-reuse --sessions 4 --cache-reserve 5120 --wgs 52 --park-mib 2048 --port "$port" "${x[@]}" >> "$log" 2>&1 &
      pid=$!; trap 'kill $pid 2>/dev/null || true' EXIT
      for _ in $(seq 240); do curl -sf -o /dev/null -m 1 "localhost:$port/health" && break; kill -0 $pid 2>/dev/null || { echo "server exited; see $log" >&2; exit 1; }; sleep .5; done
      python3 -I - "$port" "$s" bench/prompts > "$O/$s.answers.txt" <<'P'
import json, sys, threading, urllib.request
port, step, pdir = sys.argv[1:4]
def ask(text, n, key):
    b = json.dumps(dict(messages=[dict(role="user", content=text)], enable_thinking=False, max_tokens=n, temperature=0)).encode()
    r = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port, b, {"Content-Type": "application/json"})
    out[key] = json.load(urllib.request.urlopen(r, timeout=240))
P = {k: open("%s/%s.txt" % (pdir, k)).read() for k in ("chat_1", "code_1", "math_1")}
long = "Remember the number 7341.\n" + "\n".join("Line %d: the value is %d." % (i, i * 37 % 1009) for i in range(900)) + "\nWhich number did I ask you to remember? Answer with the number only."
out = {}
for k, t, n in [("sum", "What is 17*23? Answer with the number only.", 16)] + [(k, P[k], 128) for k in P] + [("long", long, 16)]: ask(t, n, k)
print(json.dumps({k: (v["choices"][0]["message"]["content"], v["choices"][0]["finish_reason"], v["usage"]) for k, v in out.items()}, indent=1, ensure_ascii=False))
if step == "server_ms":   # the same prompts, two at a time: the shared window passes of the multi-session kernel must give the same greedy text
    one = {k: out[k]["choices"][0]["message"]["content"] for k in P}
    for a, b in (("chat_1", "code_1"), ("code_1", "math_1")):
        out = {}
        th = [threading.Thread(target=ask, args=(P[k], 128, k)) for k in (a, b)]
        [t.start() for t in th]; [t.join() for t in th]
        for k in (a, b): print("concurrent", a, b, k, "same text as alone:", k in out and out[k]["choices"][0]["message"]["content"] == one[k])
P
      { grep MemAvailable /proc/meminfo; echo "VRAM used $(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) >> 20 )) MiB"; echo "end $(date -Is)"; } >> "$log"
      kill $pid; wait $pid || true; trap - EXIT ;;
    forward) run forward "$B/maavo_gpu_tests" ^variant_ ;;
    *) echo "unavailable: unknown step $s" >&2; exit 2 ;;
  esac
done
