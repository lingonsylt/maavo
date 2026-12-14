#!/usr/bin/env bash
# M0.1 reference logits and greedy-generation reference from llama.cpp.
#
# usage: ref_logits.sh <model.gguf> <outdir> [--backend hip|vulkan] [--n-cpu-moe N] [--config best_config.env]
#                      [--cpu-only] [--chunks N] [--dry-run]
#
# Produces (in <outdir>):
#   logits_c4096.kld      llama-perplexity --kl-divergence-base file over bench/corpus/parity_all.txt, ctx 4096
#   perplexity.log        the perplexity run's log (PPL of the reference itself, token count, chunk count)
#   greedy/NN_name.txt    64 greedy tokens per prompt (generated text only, --ignore-eos so it is always 64 tokens)
#   greedy/NN_name.ids    token ids of the generated text, RE-TOKENIZED with llama-tokenize (not the ids seen at generation time)
#   greedy/all.jsonl      one JSON object per prompt: id, prompt, text, ids
#   env.txt, commands.log
#
# Deterministic settings: f16 KV (no KV quantization error in the reference), flash attention on, seed 1,
# temperature 0 / top-k 1, fixed thread count, fixed ctx 4096. GPU offload placement (--n-cpu-moe) changes
# floating point order slightly, so it is recorded; --cpu-only runs the whole model on the CPU (slow, but
# independent of the GPU) and is the best choice for a gold reference.
# The Strata server must be stopped (VRAM check) unless --cpu-only is given.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODEL=""; OUT=""; BACKEND=hip; NCMOE=""; CONFIG=""; CPU_ONLY=0; CHUNKS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1;;
    --backend) BACKEND=$2; shift;;
    --n-cpu-moe) NCMOE=$2; shift;;
    --config) CONFIG=$2; shift;;
    --cpu-only) CPU_ONLY=1;;
    --chunks) CHUNKS=$2; shift;;
    -h|--help) sed -n 2,22p "$0"; exit 0;;
    *) if [ -z "$MODEL" ]; then MODEL=$1; elif [ -z "$OUT" ]; then OUT=$1; else die "unexpected argument: $1"; fi;;
  esac; shift
done
[ -n "$MODEL" ] && [ -n "$OUT" ] || die "usage: $0 <model.gguf> <outdir> [--backend hip|vulkan] [--n-cpu-moe N] [--config best_config.env] [--cpu-only] [--chunks N] [--dry-run]"
export DRY_RUN

if [ -n "$CONFIG" ]; then
  [ -f "$CONFIG" ] || die "config not found: $CONFIG"
  # shellcheck disable=SC1090
  . "$CONFIG"; [ -z "$NCMOE" ] && NCMOE=${BEST_N:-}
fi
THREADS=${THREADS:-6}; CTX=4096; CORPUS="$REPO_ROOT/bench/corpus/parity_all.txt"
resolve_backend "$BACKEND"
PPL="$BIN_DIR/llama-perplexity"; COMPL="$BIN_DIR/llama-completion"; TOK="$BIN_DIR/llama-tokenize"
[ "$BACKEND" = unsloth-hip ] && die "the unsloth build has no llama-perplexity; use --backend hip"
for b in "$PPL" "$COMPL" "$TOK"; do [ -x "$b" ] || { [ "$DRY_RUN" = 1 ] && note "missing binary (dry run continues): $b" || die "missing binary: $b"; }; done
[ -f "$CORPUS" ] || die "corpus missing: $CORPUS"

if [ "$CPU_ONLY" = 1 ]; then
  PLACE=(-ngl 0 -dev none)
else
  [ -n "$NCMOE" ] || die "give --n-cpu-moe N or --config <best_config.env> (N = number of layers whose experts stay on the CPU; 40 is always the safest)"
  PLACE=(-ngl 99 -ncmoe "$NCMOE")
fi

init_card || die "cannot read GPU sysfs"
if [ "$CPU_ONLY" = 1 ]; then note "cpu-only: GPU not used, VRAM check skipped"
elif [ "$DRY_RUN" = 1 ]; then note "dry run: VRAM check would abort if used > 1024 MiB (now $(( $(vram_used_bytes)/1048576 )) MiB on $CARD_NAME)"
else require_idle_gpu; fi

DEV_ARGS=()
if [ "$CPU_ONLY" != 1 ] && [ "$BACKEND" = vulkan ]; then DEV_ARGS=(-dev Vulkan0); fi   # the iGPU is also a Vulkan device
[ "$CPU_ONLY" = 1 ] && DEV_ARGS=()

if [ "$DRY_RUN" != 1 ]; then mkdir -p "$OUT/greedy" || die "cannot create $OUT"; capture_env "$OUT/env.txt" "$BACKEND" "$BIN_DIR"; fi
CMDLOG="$OUT/commands.log"
xrun() {  # run <cmd...> with backend env, logging the command
  if [ "$DRY_RUN" = 1 ]; then printf '+ env '; printf '%q ' ${BACKEND_ENV[@]+"${BACKEND_ENV[@]}"} "$@"; printf '\n'; return 0; fi
  { printf '%s ' "$(date +%FT%T)"; printf '%q ' "$@"; echo; } >> "$CMDLOG"
  env ${BACKEND_ENV[@]+"${BACKEND_ENV[@]}"} "$@"
}
PLACE_STR="${PLACE[*]}"
# ---- 1. reference logits ----------------------------------------------------------------------
note "1/2 perplexity with --kl-divergence-base (ctx $CTX, placement: $PLACE_STR)"
PPL_ARGS=(-m "$MODEL" -f "$CORPUS" -c "$CTX" -b "$CTX" -ub 512 "${PLACE[@]}" -fit off -fa on -ctk f16 -ctv f16 -t "$THREADS" -s 1 "${DEV_ARGS[@]}" --kl-divergence-base "$OUT/logits_c4096.kld")
[ -n "$CHUNKS" ] && PPL_ARGS+=(--chunks "$CHUNKS")
if [ "$DRY_RUN" = 1 ]; then xrun "$PPL" "${PPL_ARGS[@]}"; else
  xrun "$PPL" "${PPL_ARGS[@]}" > "$OUT/perplexity.log" 2>&1 || die "llama-perplexity failed, see $OUT/perplexity.log"
  ls -l "$OUT/logits_c4096.kld" | awk '{print "logits file bytes:", $5}' | tee -a "$OUT/perplexity.log" >&2
fi

# ---- 2. greedy generation reference ------------------------------------------------------------
note "2/2 greedy generation, 64 tokens per prompt"
for pf in "$REPO_ROOT"/bench/corpus/greedy/*.txt; do
  id=$(basename "$pf" .txt)
  COMPL_ARGS=(-m "$MODEL" -f "$pf" -n 64 -c 2048 "${PLACE[@]}" -fit off -fa on -ctk f16 -ctv f16 -t "$THREADS" -s 1 --temp 0 --top-k 1 --top-p 1 --min-p 0 --ignore-eos -no-cnv --no-display-prompt --no-warmup --simple-io --log-disable "${DEV_ARGS[@]}")
  if [ "$DRY_RUN" = 1 ]; then
    xrun "$COMPL" "${COMPL_ARGS[@]}"; echo "+ (stdout -> $OUT/greedy/$id.txt; then: $TOK -m $MODEL -f $OUT/greedy/$id.txt --ids --no-bos --log-disable > $OUT/greedy/$id.ids)"
    continue
  fi
  xrun "$COMPL" "${COMPL_ARGS[@]}" > "$OUT/greedy/$id.txt" 2> "$OUT/greedy/$id.stderr" || { echo "unavailable: greedy run for $id failed, see $OUT/greedy/$id.stderr" >&2; continue; }
  xrun "$TOK" -m "$MODEL" -f "$OUT/greedy/$id.txt" --ids --no-bos --log-disable > "$OUT/greedy/$id.ids" 2>/dev/null || echo "unavailable: tokenizing $id output failed" >&2
done
if [ "$DRY_RUN" != 1 ]; then
  python3 -I - "$OUT/greedy" "$REPO_ROOT/bench/corpus/greedy" <<'PY'
import glob, json, os, sys
out, src = sys.argv[1], sys.argv[2]
with open(os.path.join(out, "all.jsonl"), "w", encoding="utf-8") as f:
    for p in sorted(glob.glob(os.path.join(src, "*.txt"))):
        k = os.path.basename(p)[:-4]
        try:
            text = open(os.path.join(out, k + ".txt"), encoding="utf-8").read()
            ids = json.loads(open(os.path.join(out, k + ".ids")).read())
        except (OSError, ValueError) as e:
            text, ids = None, "unavailable: %s" % e
        f.write(json.dumps({"id": k, "prompt": open(p, encoding="utf-8").read(), "generated_text": text, "ids_retokenized": ids}, ensure_ascii=False) + "\n")
PY
  note "done: $OUT"
else
  note "dry run finished; nothing was executed"
fi
