#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "Usage: $0 PATH_TO_FIRST_GGUF_SHARD [server options...]" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
model=$1
shift
sdk=${MAAVO_ROCM:-$HOME/.local/opt/rocm-sdk-7.13}
if [[ ! -r $sdk/lib/libamdhip64.so.7 ]]; then
    echo "unavailable: missing $sdk/lib/libamdhip64.so.7. Set MAAVO_ROCM or run $root/install-rocm.sh." >&2
    exit 1
fi
# The updated draft block (docs: M5.4), when it is next to the model as install.sh puts it. Without it the server says in its log which block it uses.
mtp=$(dirname "$model")/mtp-Qwen4-35B-A3B-Q4_K.gguf
[[ ! -r $mtp ]] || set -- --mtp-file "$mtp" "$@"
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$root/scripts/serve_env.sh"
exec "$root/scripts/gpu_run.sh" "$root/maavo-server" --model "$model" --model-id qwen4-35b-a3b \
    --exec window --experts cache --ctx 131344 --spec 3 --spec-adaptive \
    --mtp-vocab 32768 --mtp-list "$root/config/draft_vocab_agent.i32" --mtp-request-rows 2048 \
    --miss-lanes "${MAAVO_MISS_LANES:-8}" --head "${MAAVO_HEAD:-screened}" --prefix-reuse --sessions 4 --port 8081 "$@"
