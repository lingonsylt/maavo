#!/usr/bin/env bash
# M0.1 llama.cpp baseline: best-effort partial-MoE-offload configuration on 16 GB, then measurements.
#
# usage: llamacpp_baseline.sh <model.gguf> <hip|vulkan|unsloth-hip> <outdir> [--dry-run]
#
# Stages (each is logged under <outdir>):
#   0 preflight   abort if the GPU holds > 1 GiB VRAM; capture environment
#   1 fit search  for each ubatch size: bisect the smallest --n-cpu-moe N that loads at the full context
#                 (probe with llama-completion, or an explicitly labelled estimate if it is not available),
#                 then measure N, N+2, N+4, N+8 with llama-bench and pick the fastest decode
#   2 threads     sweep CPU thread count at the chosen (N, ub)
#   3 measure     pp512/4096/16384/(LONG_PP) + tg128 at depth 0; tg128 at depth 32768 and 131072; KV q8_0
#   4 f16 ref     the same at KV f16 (N raised if the f16 KV does not fit)
#   5 family B    this fork's GPU expert cache (--moe-cache-mib auto, --moe-cache-cpu-share) via llama-batched-bench
#
# Environment knobs (all optional):
#   REPS=5 DEEP_REPS=5 THREADS=6 THREAD_LIST="6 8 12" UB_LIST="512 2048" LONG_PP="32768"
#   CTX_DEPTHS="32768 131072"  PROBE_CTX_CHAIN="131584 65792 33024 16640"  N_LAYERS=40
#   BEST_N / BEST_UB / BEST_THREADS  (skip stages 1-2 and use these)
#   SKIP_F16=1  SKIP_DEEP=1  SKIP_B=1  B_SHARES="0 0.5"  DEEP_REPS_B=3  B_FIT_TARGET=512  TRIAL_TIMEOUT=900  MAIN_TIMEOUT=7200  DRM_CARD=card1  EXTRA_BENCH_ARGS=""
set -u
# shellcheck source=common.sh
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

MODEL=""; BACKEND=""; OUT=""
for a in "$@"; do
  case "$a" in
    --dry-run) DRY_RUN=1;;
    -h|--help) sed -n 2,26p "$0"; exit 0;;
    *) if   [ -z "$MODEL" ];   then MODEL=$a
       elif [ -z "$BACKEND" ]; then BACKEND=$a
       elif [ -z "$OUT" ];     then OUT=$a
       else die "unexpected argument: $a"; fi;;
  esac
done
[ -n "$MODEL" ] && [ -n "$BACKEND" ] && [ -n "$OUT" ] || die "usage: $0 <model.gguf> <hip|vulkan|unsloth-hip> <outdir> [--dry-run]"
export DRY_RUN

REPS=${REPS:-5}; DEEP_REPS=${DEEP_REPS:-5}
THREADS=${THREADS:-6}; THREAD_LIST=${THREAD_LIST:-"6 8 12"}
UB_LIST=${UB_LIST:-"512 2048"}; LONG_PP=${LONG_PP:-"32768"}
CTX_DEPTHS=${CTX_DEPTHS:-"32768 131072"}
PROBE_CTX_CHAIN=${PROBE_CTX_CHAIN:-"131584 65792 33024 16640"}   # deepest depth + 512 slack, halving
N_LAYERS=${N_LAYERS:-40}
TRIAL_TIMEOUT=${TRIAL_TIMEOUT:-900}; MAIN_TIMEOUT=${MAIN_TIMEOUT:-7200}
EXTRA_BENCH_ARGS=${EXTRA_BENCH_ARGS:-}
# KV bytes per token used only by the "estimate" probe (plan section 4: about 25 KiB/token at 16-bit, halved for q8_0).
KV_BYTES_F16=25600; KV_BYTES_Q8=13600

resolve_backend "$BACKEND"
BENCH="$BIN_DIR/llama-bench"; COMPL="$BIN_DIR/llama-completion"
[ -f "$MODEL" ] || { [ "$DRY_RUN" = 1 ] && note "model not found (dry run continues): $MODEL" || die "model file not found: $MODEL"; }
for b in "$BENCH"; do
  [ -x "$b" ] || { [ "$DRY_RUN" = 1 ] && note "missing binary (dry run continues): $b" || die "missing binary: $b (build it first, see ref/BUILD_INFO.md)"; }
done
HAVE_COMPL=0; [ -x "$COMPL" ] && HAVE_COMPL=1
PROBE_MODE=completion
if [ "$HAVE_COMPL" = 0 ]; then PROBE_MODE=estimate; fi

if [ "$DRY_RUN" != 1 ]; then mkdir -p "$OUT/trials" "$OUT/logs" || die "cannot create $OUT"; fi
CMDLOG="$OUT/commands.log"

# ---- stage 0: preflight -----------------------------------------------------------------------
init_card || die "cannot read GPU sysfs"
if [ "$DRY_RUN" = 1 ]; then
  note "dry run: VRAM check would abort if used > 1024 MiB (now $(( $(vram_used_bytes)/1048576 )) MiB on $CARD_NAME)"
else
  require_idle_gpu
  capture_env "$OUT/env_start.txt" "$BACKEND" "$BIN_DIR"
fi
VRAM_TOTAL_MIB=$(( $(vram_total_bytes)/1048576 ))

# bench/probe commands run with the backend environment and a timeout; stdout and stderr are kept apart.
benv() { env "${BACKEND_ENV[@]}" "$@"; }

# Find the device name of the RX 7800 XT as llama.cpp sees it (needed for Vulkan, which also lists the iGPU).
DEV_ARGS=()
detect_device() {
  local lister="$COMPL"; [ -x "$lister" ] || lister="$BIN_DIR/llama-server"
  if [ "$DRY_RUN" = 1 ]; then
    echo "+ env ${BACKEND_ENV[*]:-} $lister --list-devices   # picks the line matching /$DEV_PAT/ and passes -dev <name>"
    [ "$BACKEND" = vulkan ] && DEV_ARGS=(-dev Vulkan0)
    return
  fi
  [ -x "$lister" ] || die "no binary to list devices ($lister)"
  local listing name
  listing=$(benv "$lister" --list-devices 2>&1) || true
  echo "$listing" > "$OUT/logs/list_devices.txt"
  name=$(echo "$listing" | grep -E "$DEV_PAT" | head -1 | sed -E 's/^[[:space:]]*([A-Za-z]+[0-9]+):.*/\1/')
  if [ -n "$name" ]; then DEV_ARGS=(-dev "$name"); note "device: $name"
  else die "unavailable: no device matching /$DEV_PAT/ in --list-devices output (see $OUT/logs/list_devices.txt)"; fi
}
detect_device

# run_timed <timeout_s> <stdout_file> <stderr_file> -- cmd... ; logs the command; returns the command's status.
run_timed() {
  local to=$1 so=$2 se=$3; shift 4
  if [ "$DRY_RUN" = 1 ]; then printf '+ timeout %s env ' "$to"; printf '%q ' ${BACKEND_ENV[@]+"${BACKEND_ENV[@]}"} "$@"; printf '> %s 2> %s\n' "$so" "$se"; return 0; fi
  { printf '%s ' "$(date +%FT%T)" timeout "$to" env "${BACKEND_ENV[@]}"; printf '%q ' "$@"; echo; } >> "$CMDLOG"
  timeout "$to" env "${BACKEND_ENV[@]}" "$@" > "$so" 2> "$se"
}

# measured_run <label> <timeout> <json_out> <peak_var> -- llama-bench args ...   (peak VRAM in MiB goes to $peak_var)
measured_run() {
  local label=$1 to=$2 json=$3 peakvar=$4; shift 5
  local samp="$OUT/logs/$label.vram" rc=0 pid
  if [ "$DRY_RUN" = 1 ]; then
    run_timed "$to" "$json" "$OUT/logs/$label.stderr" -- "$BENCH" "$@"; printf -v "$peakvar" 'NA'; return 0
  fi
  : > "$samp"; pid=$(start_vram_sampler "$samp")
  run_timed "$to" "$json" "$OUT/logs/$label.stderr" -- "$BENCH" "$@"; rc=$?
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  printf -v "$peakvar" '%s' "$(peak_mib "$samp")"
  return $rc
}

bench_common() {  # <n_cpu_moe> <ub> <kv> -> prints the shared llama-bench flags
  local n=$1 ub=$2 kv=$3 b=2048; [[ $ub =~ ^[0-9]+$ ]] && [ "$ub" -gt "$b" ] && b=$ub
  echo -m "$MODEL" -ngl 99 -ncmoe "$n" -fa 1 -ctk "$kv" -ctv "$kv" -ub "$ub" -b "$b" -o json
}

# ---- probe: does (N, ub, kv) load at context ctx? ---------------------------------------------
TRIALS_TSV="$OUT/fit_trials.tsv"
[ "$DRY_RUN" = 1 ] || printf 'stage\tn_cpu_moe\tubatch\tkv\tctx\tthreads\tstatus\tpeak_vram_mib\tpp_ts\ttg_ts\tnote\n' > "$TRIALS_TSV"
log_trial() { [ "$DRY_RUN" = 1 ] || printf '%s\n' "$(IFS=$'\t'; echo "$*")" >> "$TRIALS_TSV"; }

probe() {  # <N> <ub> <kv> <ctx>  -> 0 if it fits.  Uses llama-completion (real allocation at full ctx) or an estimate.
  local n=$1 ub=$2 kv=$3 ctx=$4 tag="probe_n${1}_ub${2}_${3}_c${4}" peak rc
  if [ "$PROBE_MODE" = completion ]; then
    local samp="$OUT/logs/$tag.vram" pid
    if [ "$DRY_RUN" = 1 ]; then
      run_timed "$TRIAL_TIMEOUT" /dev/null "$OUT/logs/$tag.stderr" -- "$COMPL" -m "$MODEL" -ngl 99 -ncmoe "$n" -fit off -fa on -c "$ctx" -ub "$ub" -ctk "$kv" -ctv "$kv" -t "$THREADS" "${DEV_ARGS[@]}" -no-cnv -n 1 -p "hello" --no-warmup -s 1 --temp 0
      return 0
    fi
    : > "$samp"; pid=$(start_vram_sampler "$samp")
    run_timed "$TRIAL_TIMEOUT" /dev/null "$OUT/logs/$tag.stderr" -- "$COMPL" -m "$MODEL" -ngl 99 -ncmoe "$n" -fit off -fa on -c "$ctx" -ub "$ub" -ctk "$kv" -ctv "$kv" -t "$THREADS" "${DEV_ARGS[@]}" -no-cnv -n 1 -p "hello" --no-warmup -s 1 --temp 0
    rc=$?; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; peak=$(peak_mib "$samp")
    if [ $rc -eq 0 ] && [ "$peak" != NA ] && [ "$peak" -gt $((VRAM_TOTAL_MIB-128)) ]; then rc=97; fi   # fits only by thrashing the last 128 MiB
    log_trial probe "$n" "$ub" "$kv" "$ctx" "$THREADS" "$([ $rc -eq 0 ] && echo ok || echo "fail(rc=$rc)")" "$peak" - - "llama-completion allocation probe"
    return $rc
  fi
  # estimate mode (no llama-completion in this build): small-context load + KV formula. Labelled as an estimate.
  local small="$OUT/trials/est_n${n}_ub${ub}.json" bytes=$KV_BYTES_Q8; [ "$kv" = f16 ] && bytes=$KV_BYTES_F16
  measured_run "$tag" "$TRIAL_TIMEOUT" "$small" peak -- $(bench_common "$n" "$ub" "$kv") -p 64 -n 8 -r 1 -t "$THREADS" "${DEV_ARGS[@]}"
  rc=$?; [ "$DRY_RUN" = 1 ] && return 0
  if [ $rc -eq 0 ] && [ "$peak" != NA ]; then
    local need=$(( peak + ctx*bytes/1048576 ))
    [ "$need" -gt $((VRAM_TOTAL_MIB-256)) ] && rc=96
    log_trial probe "$n" "$ub" "$kv" "$ctx" "$THREADS" "$([ $rc -eq 0 ] && echo ok-ESTIMATE || echo "fail-ESTIMATE(rc=$rc)")" "$peak" - - "ESTIMATE: peak at small ctx + ctx*${bytes}B; not a real allocation"
  else
    log_trial probe "$n" "$ub" "$kv" "$ctx" "$THREADS" "fail(rc=$rc)" "${peak:-NA}" - - "small-context load failed"
  fi
  return $rc
}

# smallest N in [0, N_LAYERS] with probe ok (monotone assumption: fewer CPU experts needs more VRAM)
bisect_min_n() {  # <ub> <kv> <ctx> -> echo N, or "none"
  local ub=$1 kv=$2 ctx=$3 lo=0 hi=$N_LAYERS mid
  if [ "$DRY_RUN" = 1 ]; then probe $((N_LAYERS/2)) "$ub" "$kv" "$ctx" >&2; echo "<N_min(ub=$ub)>"; return; fi
  probe "$hi" "$ub" "$kv" "$ctx" >&2 || { echo none; return; }
  while [ "$lo" -lt "$hi" ]; do
    mid=$(( (lo+hi)/2 ))
    if probe "$mid" "$ub" "$kv" "$ctx" >&2; then hi=$mid; else lo=$((mid+1)); fi
  done
  echo "$hi"
}

PROBE_CTX=""
choose_probe_ctx() {  # first context in the chain that loads with all experts on the CPU
  local c
  if [ "$DRY_RUN" = 1 ]; then PROBE_CTX=${PROBE_CTX_CHAIN%% *}; return; fi
  for c in $PROBE_CTX_CHAIN; do
    if probe "$N_LAYERS" "$(echo "$UB_LIST" | awk '{print $1}')" q8_0 "$c"; then PROBE_CTX=$c; return; fi
    note "context $c does not load even with all experts on the CPU; trying a smaller one"
  done
  PROBE_CTX=none
}

BEST_N=${BEST_N:-}; BEST_UB=${BEST_UB:-}; BEST_THREADS=${BEST_THREADS:-$THREADS}

if [ -z "$BEST_N" ] || [ -z "$BEST_UB" ]; then
  # ---- stage 1: fit search --------------------------------------------------------------------
  note "stage 1: fit search (probe mode: $PROBE_MODE)"
  choose_probe_ctx
  if [ "$PROBE_CTX" = none ]; then
    echo "unavailable: no context in [$PROBE_CTX_CHAIN] loads on $BACKEND even with every expert on the CPU (see $OUT/logs/probe_*.stderr)" | tee "$OUT/UNAVAILABLE.txt" >&2
    exit 3
  fi
  note "probe context: $PROBE_CTX"
  best_tg=-1; best_pp=-1
  for ub in $UB_LIST; do
    nmin=$(bisect_min_n "$ub" q8_0 "$PROBE_CTX")
    note "ub=$ub: smallest N that loads at ctx $PROBE_CTX: $nmin"
    [ "$nmin" = none ] && continue
    if [ "$DRY_RUN" = 1 ]; then cands="<N_min> <N_min+2> <N_min+4> <N_min+8>"; else
      cands=""; for d in 0 2 4 8; do n=$((nmin+d)); [ "$n" -le "$N_LAYERS" ] && cands="$cands $n"; done; fi
    for n in $cands; do
      tj="$OUT/trials/speed_n${n}_ub${ub}.json"
      measured_run "speed_n${n}_ub${ub}" "$TRIAL_TIMEOUT" "$tj" peak -- $(bench_common "$n" "$ub" q8_0) -p 2048 -n 128 -d 0 -r 2 -t "$THREADS" "${DEV_ARGS[@]}" $EXTRA_BENCH_ARGS
      rc=$?; [ "$DRY_RUN" = 1 ] && continue
      if [ $rc -ne 0 ]; then log_trial speed "$n" "$ub" q8_0 2048 "$THREADS" "fail(rc=$rc)" "$peak" - - "see logs/speed_n${n}_ub${ub}.stderr"; continue; fi
      read -r pp tg < <(python3 -I "$BENCH_DIR/bench_summary.py" extract "$tj" 2048 128)
      log_trial speed "$n" "$ub" q8_0 2048 "$THREADS" ok "$peak" "$pp" "$tg" ""
      [ "$tg" = NA ] && continue
      # best = highest tg128; within 2% of the best, prefer higher pp2048
      if awk -v t="$tg" -v b="$best_tg" -v p="$pp" -v bp="$best_pp" 'BEGIN{exit !(t>b*1.02 || (t>=b*0.98 && p>bp))}'; then
        best_tg=$tg; best_pp=$pp; BEST_N=$n; BEST_UB=$ub
      fi
    done
  done
  if [ "$DRY_RUN" = 1 ]; then BEST_N="<best_N>"; BEST_UB=${UB_LIST%% *}   # placeholder: the fit stage picks the real value
  else
    [ -n "$BEST_N" ] || { echo "unavailable: no (N, ub) trial produced a decode measurement; see $TRIALS_TSV" | tee "$OUT/UNAVAILABLE.txt" >&2; exit 3; }
    note "fit result: N=$BEST_N ub=$BEST_UB (pp2048=$best_pp tg128=$best_tg)"
  fi
  # ---- stage 2: thread sweep ------------------------------------------------------------------
  note "stage 2: thread sweep at N=$BEST_N ub=$BEST_UB"
  tl=$(echo "$THREAD_LIST" | tr ' ' ',')
  tj="$OUT/trials/threads.json"
  measured_run threads "$TRIAL_TIMEOUT" "$tj" peak -- $(bench_common "$BEST_N" "$BEST_UB" q8_0) -p 2048 -n 128 -d 0 -r 2 -t "$tl" "${DEV_ARGS[@]}" $EXTRA_BENCH_ARGS
  if [ "$DRY_RUN" != 1 ]; then
    # llama-bench reports n_threads per row; pick the thread count with the highest tg128 median
    BEST_THREADS=$(python3 -I - "$tj" "$THREADS" <<'PY'
import json, statistics, sys
txt = open(sys.argv[1]).read()
rows = json.loads(txt[txt.find("["):]) if "[" in txt else []
best = None
for r in rows:
    if r.get("n_gen") == 128 and r.get("n_prompt") == 0:
        m = statistics.median(r["samples_ts"])
        if best is None or m > best[0]:
            best = (m, r["n_threads"])
print(best[1] if best else sys.argv[2])
PY
)
    for t in $(echo "$THREAD_LIST"); do log_trial threads "$BEST_N" "$BEST_UB" q8_0 2048 "$t" "see trials/threads.json" "$peak" - - ""; done
    note "threads: $BEST_THREADS"
  fi
fi

if [ "$DRY_RUN" != 1 ]; then
  { echo "BEST_N=$BEST_N"; echo "BEST_UB=$BEST_UB"; echo "BEST_THREADS=$BEST_THREADS"; echo "PROBE_CTX=${PROBE_CTX:-skipped}"; echo "PROBE_MODE=$PROBE_MODE"; } > "$OUT/best_config.env" || die "cannot write best_config.env"
fi

# ---- stage 3 and 4: measurements --------------------------------------------------------------
# measure_set <kv> <label> <full|reduced>
measure_set() {
  local kv=$1 label=$2 mode=$3 n=$BEST_N d dj rc tries pplist
  pplist="512,4096,16384"; for p in $LONG_PP; do pplist="$pplist,$p"; done
  [ "$mode" = reduced ] && pplist="512,4096"
  note "measuring $label (kv=$kv, N=$n, ub=$BEST_UB, threads=$BEST_THREADS)"
  measured_run "main_$label" "$MAIN_TIMEOUT" "$OUT/${label}_depth0.json" peak -- $(bench_common "$n" "$BEST_UB" "$kv") -p "$pplist" -n 128 -d 0 -r "$REPS" -t "$BEST_THREADS" "${DEV_ARGS[@]}" $EXTRA_BENCH_ARGS
  [ "$DRY_RUN" = 1 ] || echo "peak_vram_mib[$label depth0]=$peak" >> "$OUT/peak_vram.txt"
  [ "${SKIP_DEEP:-0}" = 1 ] && return
  for d in $CTX_DEPTHS; do
    if [[ ${PROBE_CTX:-} =~ ^[0-9]+$ ]] && [ $((d+256)) -gt "$PROBE_CTX" ]; then
      echo "unavailable: depth $d needs a context of $((d+256)) but only $PROBE_CTX loaded in the fit stage ($label)" | tee -a "$OUT/UNAVAILABLE.txt" >&2; continue
    fi
    tries=0; n=$BEST_N
    while :; do
      measured_run "deep_${label}_d${d}_n${n}" "$MAIN_TIMEOUT" "$OUT/${label}_depth${d}.json" peak -- $(bench_common "$n" "$BEST_UB" "$kv") -p 0 -n 128 -d "$d" -r "$DEEP_REPS" -t "$BEST_THREADS" "${DEV_ARGS[@]}" $EXTRA_BENCH_ARGS
      rc=$?
      [ "$DRY_RUN" = 1 ] && break
      echo "peak_vram_mib[$label depth$d N=$n]=$peak rc=$rc" >> "$OUT/peak_vram.txt"
      if [ $rc -eq 0 ]; then break; fi
      tries=$((tries+1))
      if [ $tries -gt 3 ] || [ "$n" -ge "$N_LAYERS" ]; then
        echo "unavailable: depth $d at kv=$kv failed after raising N to $n (rc=$rc), see logs/deep_${label}_d${d}_n${n}.stderr" | tee -a "$OUT/UNAVAILABLE.txt" >&2
        break
      fi
      n=$((n+2)); [ "$n" -gt "$N_LAYERS" ] && n=$N_LAYERS
      note "depth $d failed (rc=$rc); retrying with N=$n"
    done
  done
}

measure_set q8_0 q8_0 full

if [ "${SKIP_F16:-0}" != 1 ]; then
  # f16 KV is bigger: raise N until the full-context probe fits (recorded in fit_trials.tsv)
  n16=$BEST_N
  if [ "$DRY_RUN" != 1 ] && [ -n "${PROBE_CTX:-}" ] && [ "$PROBE_CTX" != none ]; then
    while ! probe "$n16" "$BEST_UB" f16 "$PROBE_CTX"; do
      n16=$((n16+2)); if [ "$n16" -ge "$N_LAYERS" ]; then n16=$N_LAYERS; break; fi
    done
    note "f16 reference uses N=$n16"
  elif [ "$DRY_RUN" = 1 ]; then
    probe "$BEST_N" "$BEST_UB" f16 "${PROBE_CTX_CHAIN%% *}"; n16="<N for f16 (raised until the probe fits)>"
  fi
  SAVE_N=$BEST_N; BEST_N=$n16
  measure_set f16 f16ref reduced
  BEST_N=$SAVE_N
fi

# ---- stage 5: family B = this llama.cpp fork's GPU expert cache (--moe-cache-mib), via llama-batched-bench -------
# llama-bench has no flag for the cache, so these runs use llama-batched-bench (one process per repetition).
# Its "decode at depth" is the decode that follows a prompt of the given length (pp), not a pre-filled depth.
BB="$BIN_DIR/llama-batched-bench"
bb_run() {  # <label> <timeout> <jsonl_out> <peakvar> -- args...   (like measured_run, but for llama-batched-bench)
  local label=$1 to=$2 out=$3 peakvar=$4; shift 5
  local samp="$OUT/logs/$label.vram" rc=0 pid
  if [ "$DRY_RUN" = 1 ]; then run_timed "$to" "$out" "$OUT/logs/$label.stderr" -- "$BB" "$@"; printf -v "$peakvar" 'NA'; return 0; fi
  : > "$samp"; pid=$(start_vram_sampler "$samp")
  run_timed "$to" "$out" "$OUT/logs/$label.stderr" -- "$BB" "$@"; rc=$?
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  printf -v "$peakvar" '%s' "$(peak_mib "$samp")"
  return $rc
}
if [ "${SKIP_B:-0}" != 1 ]; then
  if [ ! -x "$BB" ] && [ "$DRY_RUN" != 1 ]; then
    echo "unavailable: family B (--moe-cache-mib) needs $BB, which this build does not have" | tee -a "$OUT/UNAVAILABLE.txt" >&2
  else
    BCTX=${PROBE_CTX:-131584}; [[ $BCTX =~ ^[0-9]+$ ]] || BCTX=131584
    BB_BATCH=2048; [[ $BEST_UB =~ ^[0-9]+$ ]] && [ "$BEST_UB" -gt 2048 ] && BB_BATCH=$BEST_UB
    B_BASE=(-m "$MODEL" -ngl 99 -fa on -c "$BCTX" -fitc "$BCTX" -fitt "${B_FIT_TARGET:-512}" -ctk q8_0 -ctv q8_0 -ub "$BEST_UB" -b "$BB_BATCH" -t "$BEST_THREADS" -npl 1 --output-format jsonl "${DEV_ARGS[@]}")
    note "stage 5: family B (GPU expert cache), context $BCTX"
    b_best_tg=-1; B_BEST_N=""; B_BEST_SHARE=""
    if [ "$DRY_RUN" = 1 ]; then B_NS="$N_LAYERS <N_A_best>"; else B_NS="$N_LAYERS $BEST_N $(( (N_LAYERS+BEST_N)/2 ))"; fi
    for bn in $(printf '%s\n' $B_NS | awk '!seen[$0]++'); do
      for sh in ${B_SHARES:-0 0.5}; do
        tag="moeB_n${bn}_share${sh}"; bj="$OUT/trials/$tag.jsonl"
        bb_run "$tag" "$TRIAL_TIMEOUT" "$bj" peak -- "${B_BASE[@]}" -ncmoe "$bn" --moe-cache-mib auto --moe-cache-cpu-share "$sh" -npp 2048 -ntg 128
        rc=$?; [ "$DRY_RUN" = 1 ] && continue
        if [ $rc -ne 0 ]; then log_trial moeB "$bn" "$BEST_UB" q8_0 "$BCTX" "$BEST_THREADS" "fail(rc=$rc)" "$peak" - - "share=$sh; see logs/$tag.stderr"; continue; fi
        read -r pp tg < <(python3 -I "$BENCH_DIR/bench_summary.py" bjsonl "$bj" 2048)
        log_trial moeB "$bn" "$BEST_UB" q8_0 "$BCTX" "$BEST_THREADS" ok "$peak" "$pp" "$tg" "share=$sh"
        if [ "$tg" != NA ] && awk -v t="$tg" -v b="$b_best_tg" 'BEGIN{exit !(t>b)}'; then b_best_tg=$tg; B_BEST_N=$bn; B_BEST_SHARE=$sh; fi
      done
    done
    if [ "$DRY_RUN" = 1 ]; then B_BEST_N="<B_N>"; B_BEST_SHARE="<B_share>"; fi
    if [ -z "$B_BEST_N" ]; then
      echo "unavailable: no family-B trial produced a measurement (see $TRIALS_TSV)" | tee -a "$OUT/UNAVAILABLE.txt" >&2
    else
      if [ "$DRY_RUN" != 1 ]; then echo "B_BEST_N=$B_BEST_N" >> "$OUT/best_config.env"; echo "B_BEST_SHARE=$B_BEST_SHARE" >> "$OUT/best_config.env"; fi
      B_RUN=("${B_BASE[@]}" -ncmoe "$B_BEST_N" --moe-cache-mib auto --moe-cache-cpu-share "$B_BEST_SHARE")
      PPS="512,4096,16384"; for p in $LONG_PP; do PPS="$PPS,$p"; done
      for i in $(seq 1 "$REPS"); do
        bb_run "moeB_main_rep$i" "$MAIN_TIMEOUT" "$OUT/moeB_main_rep$i.jsonl" peak -- "${B_RUN[@]}" -npp "$PPS" -ntg 128
        [ "$DRY_RUN" = 1 ] && break
      done
      if [ "${SKIP_DEEP:-0}" != 1 ]; then
        for i in $(seq 1 "${DEEP_REPS_B:-3}"); do
          bb_run "moeB_deep_rep$i" "$MAIN_TIMEOUT" "$OUT/moeB_deep_rep$i.jsonl" peak -- "${B_RUN[@]}" -npp "131072" -ntg 128
          [ "$DRY_RUN" = 1 ] && break
        done
      fi
    fi
  fi
fi

if [ "$DRY_RUN" != 1 ]; then
  capture_env "$OUT/env_end.txt" "$BACKEND" "$BIN_DIR"
  python3 -I "$BENCH_DIR/bench_summary.py" table "$OUT"/*.json > "$OUT/summary.md"
  ls "$OUT"/moeB_*_rep*.jsonl >/dev/null 2>&1 && python3 -I "$BENCH_DIR/bench_summary.py" bsummary "$OUT"/moeB_*_rep*.jsonl >> "$OUT/summary.md"
  note "done. summary: $OUT/summary.md  fit trials: $TRIALS_TSV  config: $OUT/best_config.env"
else
  note "dry run finished; nothing was executed"
fi
