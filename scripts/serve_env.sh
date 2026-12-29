# Sourced by scripts/serve.sh and the release's serve.sh: the engine switches production runs with (docs/reports/round_2026-12.md).
# The engine's own defaults are off. A value set by the caller wins, so `NAME=0 maavo restart` turns one off until the next start.
export MAAVO_SPEC_GATE=${MAAVO_SPEC_GATE-1}                    # V1: sampled rounds verify only drafts the model is sure of
export MAAVO_ROUND_OPTS=${MAAVO_ROUND_OPTS-12}                 # V2: a sampled round as one chain on the GPU
export MAAVO_SPEC_COPY=${MAAVO_SPEC_COPY-24}                   # drafts copied from the text after this many matching tokens (docs/reports/drafting_2026-12.md)
