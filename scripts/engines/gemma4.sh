#!/usr/bin/env bash
# Starts the Gemma 4 server with its settings. scripts/maavo.sh calls every engine but Qwen4 (scripts/serve.sh) this way:
#   scripts/engines/<engine>.sh PROGRAM --model FILE --model-id ID --profile MODE --vram-reserve MIB
set -euo pipefail
program=$1; shift
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../gpu_run.sh" "$program" --ctx 32768 --thinking off --port 8081 "$@"
