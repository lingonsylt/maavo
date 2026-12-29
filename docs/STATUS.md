# Status

Last updated 2026-12-29. Keep this page short: change a line when your work changes it, and put the details in a report. The full history is section 14 of `docs/archive/MASTER_PLAN.md`; "log" below means that section.

## Done

- **Engine:** loader and tokenizer, correct forward pass, expert cache, speculative decoding with MTP, batched prefill, 128K context, prefix reuse (M0 to M7).
- **Server:** OpenAI and Anthropic endpoints, `maavo` launcher, two models (regular and abliterated), image input (M9, M11, M12). Concurrent decode exists but is opt-in (M10).
- **Dashboard** with controls, history and an MCP server for agents (M13).
- **More than one engine:** each model has its own in `src/models/<name>/`, and `docs/RUNBOOK_new_model.md` is the way to add one, with a gate per step. Tried out with Gemma 4 26B-A4B up to step 2: correct, not optimised, hidden from the menus (`docs/reports/multi_model.md`).
- **Installer and releases** up to v0.1.0-rc.3 (`docs/RELEASES.md`).

Decode speed at the server's default sampling, tokens/s (`docs/reports/round_2026-12.md`):

| | agent sessions | long replies |
|---|---|---|
| Regular, monitors settings | 141.04 | 145.84 |
| Regular, headless | 162.35 | 171.06 |
| Abliterated, monitors settings | 111.27 | 120.63 |

The original target was a median of 180 tokens/s on short prompts. No recorded result reaches it.

## Parked

- **Configurable context windows (M14):** branch `parked/m14-context-window`; how to resume is in `docs/design/m14_parked.md` on that branch. Its fixes have not run on the GPU.

## Open

These items are unscheduled.

- **The next model:** candidates are at the end of `docs/RUNBOOK_new_model.md`. Or steps 3 and 4 for Gemma 4, against llama.cpp, because Strata does not support it.
- **Strata as the baseline for Qwen4:** on the same 11 requests maavo is faster in each, but Strata's numbers are of 2026-12-11 with an older version (`docs/reports/multi_model.md`). A run in turns against the newest Strata is open.
- **A 4th draft token:** might save 3.7 to 8.4% on code edits, little on agent work (estimate, `task_v1_report.md`). There is no kernel for 5 tokens.
- **Refills by the DMA engine (SDMA):** might save about 0.3 ms per round with the monitors settings (estimate, `task_v3_report.md`). SDMA hung the GPU once. The test in `bench/sdma_litmus` was never run; ask the maintainer first.
- **56 or 60 workgroups with monitors:** untested, needs somebody at the screen.
- **Snapshots of the recurrent state (V5):** stopped early, no result.
- **Abliterated model:** has no shell or fused kernels, and uses the regular model's expert profile.
- **Windows port:** the platform layer covers `doctor`; file mapping and other calls the engine needs report `unavailable`. Never run on a Windows target.

Not verified:

- stutter with a screen attached since the December round;
- speed with images, or with `--concurrent`, with all December switches on;
- why the argmax hash at 32K differs between 52 and 60 workgroups.

Known limits: images do not work with `--concurrent` or UD-IQ3_XXS. The release package has no expert profile.

## Rejected or shelved

Do not retry these without a new reason.

| Idea | Why | Where |
|---|---|---|
| DFlash drafter (M8) | accepts fewer tokens than MTP | `task_m8.1_report.md` |
| Our own quantization format (D14) | estimated decode gain at most 4.4% | `task_m12.2_report.md` |
| UD-IQ3_XXS in the menu | little speed for a clear loss of quality | log, 2026-12-22 |
| CPU computes missed experts (M9.6) | study: no gain | `task_m9.6_report.md` |
| Splitting the decode kernel by phase (D6) | a kernel boundary costs about 19 µs | `task_m7.17_report.md` |
| Micro-tuning single decode phases | three tasks in a row kept nothing | `task_m7.9`, `m7.10`, `m7.12` |
| Clock and power settings (D15) | stock is fastest | log, 2026-12-16 |
| Sparse-attention KV block cache (M10.7) | too much churn, too few slots | log, 2026-12-16 |
| Cleaning spill images in the background (M10.6b) | no faster switch, slower decode | `task_m10.6b_report.md` |
| Less LDS traffic in pair attention (M6.12) | slower prefill | `task_m6.12_report.md` |
| Concurrent decode as the default (M10.4) | time-slicing stays the production default | `task_m10.4_report.md` |
| Sharing the pinned store (`MAAVO_STORE_SHARE`) | hung in the driver | `task_m7.5_report.md` |
| Holding refills after a prefill, permanent scratch rows | help only very short replies | `pi_refill_after_loan.md` |
| Block verification, `--engram-prestage`, plain launches, drafts looked up in the text, other gate thresholds | below the bar or slower | `round_2026-12.md` |

Reports are in `docs/reports/`.

## Design rules that experiments paid for

- Map all memory when the engine opens. No driver calls while it runs (`task_m7.4c_report.md`).
- Only shaders write expert-cache slots.
- End prefill chunks and place checkpoints at multiples of 64 positions; anywhere else the recurrent scan rounds differently and prefix reuse stops being exact.
- A persistent kernel does not share the GPU with other work.
- `scripts/serve_env.sh` switches the production options on; the engine's own defaults stay off.
- Background disk work during decode needs a rate limit and its own decode A/B.

## Historical sources (require the original Git history)

- 120 one-off bench scripts of finished tasks: `git show 6bba657:scripts/bench/<name>`.
