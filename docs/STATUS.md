# Status

Last updated 2026-12-31. Keep this page short and put detailed evidence in reports. “Log” refers to the selected experiments in [section 14](archive/MASTER_PLAN.md#14-revision-log).

## Done

- **Engine:** loader and tokenizer, correct forward pass, expert cache, speculative decoding with MTP, batched prefill, 128K context, prefix reuse (M0 to M7).
- **Server:** OpenAI and Anthropic endpoints, `maavo` launcher, two models (regular and abliterated), image input (M9, M11, M12). The memory for a parked session is pinned between requests, not during one: 28 of the last 300 requests had waited 522 ms for it on average. Concurrent decode exists but is opt-in (M10).
- **Dashboard** with controls, history and an MCP server for agents (M13).
- **More than one engine:** each model has its own in `src/models/<name>/`, and `docs/RUNBOOK_new_model.md` is the way to add one, with a gate per step. Tried out with Gemma 4 26B-A4B up to step 2: correct, not optimised, hidden from the menus (`docs/reports/multi_model.md`).
- **Installer and releases** for Linux on gfx1101. See the [release candidates](https://github.com/lingonsylt/maavo/releases) and [installation guide](RELEASES.md).
- **Pull request tests** on GitHub: CPU tests and a compile of the GPU code, no GPU tests (`docs/RUNBOOK_tests.md`).

Decode speed at the server's default sampling, tokens/s (`docs/reports/round_2026-12.md`):

| | agent sessions | long replies |
|---|---|---|
| Regular, monitors settings | 141.04 | 145.84 |
| Regular, headless | 162.35 | 171.06 |
| Abliterated, monitors settings | 111.27 | 120.63 |

Since then (the table was not measured again):

- Drafts copied from the text (after 24 equal tokens, `--spec-copy`): 3.24% less time per token when a reply rewrites a file, no change elsewhere (`docs/reports/drafting_2026-12.md`).
- Code, weights and missing experts of the decode window arrive ahead of time: 20.39% less time per round, 137 → 172 tokens/s on 8 prompts of 19K to 40K tokens, regular model, monitors settings (`docs/reports/task_hotpath_report.md`).
- One set of decode kernels for every model file, window size and the draft chain: 7.09% less time per round, 172 → 185 tokens/s on the same prompts; the abliterated model 31.11% less, 96 → 140 (`docs/reports/task_decode_shell_report.md`).
- Weights leave the caches first, faster sparse attention, the hardware's own instruction prefetch: 10.72% less time per round, 185 → 207 tokens/s on the same prompts (`docs/reports/task_cache_policy_report.md`).
- The output head finds the best rows in a two-bit sketch of its matrix and computes only those: 3.95% less time per round, 207 → 216 tokens/s on the same prompts (`docs/reports/task_screened_head_report.md`).
- Two workgroups read weights ahead into the Infinity Cache, activations in 16 bits, a recurrent state that takes 229 MiB less: 16.4% less time per token, 220 → 263 tokens/s on the same prompts with two seeds (`docs/reports/task_read_ahead_report.md`).
- Routers in 16 bits, the sketch also for the draft head, two attention phases that overlap with their neighbours, and a draft gate with four thresholds: 2 to 5% less time per pass, 20% less per chain of three drafts, 264 → 272 tokens/s on the same prompts with one seed (`docs/reports/task_shorter_rounds_report.md`).
- A round in two launches instead of five. The decode window takes its inputs itself, starts before its engram rows are read, and verifies its drafts: 2.00% less time per round on 4 prompts of 37K to 39K tokens (`docs/reports/task_round_launches_report.md`).
- The output matrix lies in host memory, and a pass fetches the few rows it needs: six more experts per layer in VRAM, 1.56% less time per round on the same 4 prompts, 442 MiB more pinned RAM (`docs/reports/task_host_head_report.md`).
- Activations lie in LDS so that no two lanes ask one bank for different words: 0.42% less time per round on 8 prompts. A round can have a fourth draft (`--spec 4`), which is no faster (`docs/reports/task_fourth_draft_report.md`).
- The expert cache follows the free VRAM: it keeps 3072 MiB really free at all times instead of 5120 MiB at the start, and gives memory back when other programs need it. 25 more rows of experts, 4.88% less time per round on 8 prompts. Experts move out of rows that the prefill borrows, which saves about 10 ms at the start of a reply (`docs/reports/task_elastic_cache_report.md`).
- The raw keys of the indexer lie in a ring: a KV cache of 128K positions takes 352 MiB less, the rows of a parked session 19% less. New thresholds for the draft gate: 0.73% less time per token on 8 prompts with 32 seeds (same report).
- All steps since `343aded` together, server against server on 8 conversations with follow-ups: 11.70% less time per token, 277.5 → 314.2 tokens/s. The abliterated model 20.45% less, 210.8 → 266.5 tokens/s (`docs/reports/server_comparison_2026-12-31.md`).

Prompts: a third less time since 2026-12-31. 36,864 tokens take 6.5 s instead of 10.2 s (3622 → 5628 tokens/s), 200 new tokens behind 30,000 take 143 ms instead of 202 ms. A second step on the same day took another 4.1% off long prompts, 5646 → 5889 tokens/s for 36,864 tokens (`docs/reports/task_prefill_speed_report.md`). With the output matrix in host memory 200 new tokens behind 30,000 take 109 ms. In the comparison of the two servers a follow-up of 300 to 1000 tokens took 269 ms on average instead of 343.

The original target was a median of 180 tokens/s on short prompts. Short prompts were not measured again since December; the 8 long prompts above are past it.

## Parked

- **Configurable context windows (M14):** branch `parked/m14-context-window`; how to resume is in `docs/design/m14_parked.md` on that branch. Its fixes have not run on the GPU.
- **DFlash2 drafter on the GPU, windows of 5 to 8 tokens:** branch `parked/dflash2-gpu`. Both work, neither pays (`docs/reports/drafting_2026-12.md`).

## Open

These items are unscheduled.

- **The next model:** candidates are at the end of `docs/RUNBOOK_new_model.md`. Or steps 3 and 4 for Gemma 4, against llama.cpp, because Strata does not support it.
- **Strata as the baseline for Qwen4:** on the same 11 requests maavo is faster in each, but Strata's numbers are of 2026-12-11 with an older version (`docs/reports/multi_model.md`). A run in turns against the newest Strata is open.
- **56 or 60 workgroups with monitors:** untested, needs somebody at the screen.
- **Snapshots of the recurrent state (V5):** stopped early, no result.
- **Abliterated model:** uses the regular model's expert profile.
- **Windows port:** the platform layer covers `doctor`; file mapping and other calls the engine needs report `unavailable`. Never run on a Windows target.

Not verified:

- copied drafts headless and with the abliterated model;
- stutter with a screen attached since the December round;
- speed with images, or with `--concurrent`, with all December switches on;
- headless speed since the decode window changed (`task_hotpath_report.md` and the reports after it). The workgroups that read ahead are off on a full grid until somebody measures them there;
- images with UD-IQ3_XXS (no longer refused).

Known limits: images do not work with `--concurrent`. The release package has no expert profile.

## Rejected or shelved

Do not retry these without a new reason.

| Idea | Why | Where |
|---|---|---|
| DFlash2 drafter (M8, corrected in December) | equal to MTP when greedy, about 5% slower on agent work at temperature 1 (simulated) | `drafting_2026-12.md` |
| Published retrained MTP blocks (ChainTuned v5, full256-opd) | accept fewer tokens at temperature 1 | `drafting_2026-12.md` |
| A 4th draft | `--spec 4` works, but the 5th token of a pass brings its own missing experts: 1.9 ms with 150 rows of experts, 2.5 ms with 125. No faster on prompts with either, nor in agent sessions with 150 rows: +0.32% [-1.11, +1.77] | `task_fourth_draft_report.md`, `task_elastic_cache_report.md`, `server_comparison_2026-12-31.md` |
| LLVM's scheduler `max-ilp` for the decode kernels | resident passes 1.3 to 2.8 ms slower; for single phases only: no gain | `task_fourth_draft_report.md` |
| Our own quantization format (D14) | estimated decode gain at most 4.4% | `task_m12.2_report.md` |
| UD-IQ3_XXS in the menu | little speed for a clear loss of quality | log, 2026-12-22 |
| CPU computes missed experts (M9.6) | study: no gain | `task_m9.6_report.md` |
| Splitting the decode kernel by phase (D6) | a kernel boundary costs about 19 µs | `task_m7.17_report.md` |
| Micro-tuning single decode phases | three tasks in a row kept nothing. It pays once code and weights arrive before the phase starts (`task_hotpath_report.md`) | `task_m7.9`, `m7.10`, `m7.12` |
| Code read several phases ahead, scouts in the code of the next phase, kernels at other addresses, non-temporal stores for landing experts | no effect or slower | `task_cache_policy_report.md` |
| Expert cache: more of the prompt for its policy, other half-lives, filling free cells | no fewer misses in the simulator | `task_cache_policy_report.md` |
| Clock and power settings (D15) | stock is fastest | log, 2026-12-16 |
| Sparse-attention KV block cache (M10.7) | too much churn, too few slots | log, 2026-12-16 |
| Cleaning spill images in the background (M10.6b) | no faster switch, slower decode | `task_m10.6b_report.md` |
| Less LDS traffic in pair attention (M6.12) | slower prefill | `task_m6.12_report.md` |
| Concurrent decode as the default (M10.4) | time-slicing stays the production default | `task_m10.4_report.md` |
| Sharing the pinned store (`MAAVO_STORE_SHARE`) | hung in the driver | `task_m7.5_report.md` |
| Holding refills after a prefill, permanent scratch rows | help only very short replies | `pi_refill_after_loan.md` |
| Block verification, engram prestaging | below the bar | `round_2026-12.md` |
| Overlapping the experts' two phases; a longer read-ahead in quiet phases; weights read ahead between the launches of a round | slower, or less than 0.3% | `task_shorter_rounds_report.md` |
| Prefill: products in BF16, the output of a block added inside the second product of the hyper-connection, the residual in blocks | no difference at the card's power limit, or at most 1% in the benchmark | `task_prefill_speed_report.md` |
| Missing experts fetched ahead by a forecast of the next block's routes | +0.02 to +0.12 ms per round; a perfect forecast would save 0.28 of 8 ms | `task_expert_forecast_report.md`, branch `parked/expert-forecast` |

Reports are in `docs/reports/`.

## Design rules that experiments paid for

- Map all memory when the engine opens. No driver calls while it runs (`task_m7.4c_report.md`).
- Only shaders write expert-cache slots.
- The PCIe link goes to sleep after 50 to 100 µs without traffic, and the read that wakes it takes 70 µs. A kernel that needs experts from the host keeps it awake (`task_round_launches_report.md`).
- A kernel waits for the host only with a way out, and while it waits the host queues nothing that can block.
- End prefill chunks and place checkpoints at multiples of 64 positions; anywhere else the recurrent scan rounds differently and prefix reuse stops being exact.
- A persistent kernel does not share the GPU with other work.
- The logits do not depend on the number of workgroups, on the tokens per pass or on who reads ahead. A reply that changes with one of them is a bug: that is how the last one was found (`task_read_ahead_report.md`).
- The programs' defaults are the production settings (`SpecConfig::usual()`, `maavo-server --help`). The launch scripts add only what depends on the machine: model files, room for the desktop, workgroups.
- Background disk work during decode needs a rate limit and its own decode A/B.

## Historical sources

- 120 one-off bench scripts of finished tasks: `git show 3196215:scripts/bench/<name>`.
- 74 more of them, the sources in `bench/spikes/` and `bench/sdma_litmus/`, the isolated-phase benchmark (`phase_bench.hip`) and the switched-off experiments of the window kernel: `git show e431abc:<path>`.
- The decode kernels before there was one set of them, `--exec persistent`, engram prestaging, `bench/kernels/`: `git show e431abc:<path>`.
- The programs of finished studies (`scripts/study/`, the dump tool of the head study, router prediction in `maavo-ref`), the CPU reference of the DFlash2 drafter, and the `.maavo` pack format with `maavo-pack`, which no engine ever read: `git show ba348cf:<path>`.
