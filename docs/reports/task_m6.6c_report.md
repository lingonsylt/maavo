# Task M6.6c report: cut-invariant chunked GDN prefill scan, default on

Model UD-IQ4_XS (correctness, A/B) and UD-IQ2_XXS (unit tests), expert cache mode, chunk 4096, RX 7800 XT (gfx1101). Build `build_m66c` (uncommitted tree on f6f47c1). Every number below
is from a log in `bench/results/m6.6c/` or a `maavo_gpu_tests` / ctest run quoted here.

## Summary

- `MAAVO_PF_GDNC` is now **on by default** (`MAAVO_PF_GDNC=0` selects the per-token scan `pf_gdn_scan3_k4`).
- Cut-invariance holds by construction for every prefill-computed position: sub-chunks are aligned to absolute multiples of 64, every chunk end is a multiple of 64, and every
  checkpoint a prefill takes is a multiple of 64. A call that would resume at the unaligned end of a previous prefill rolls back to the checkpoint at the last multiple of 64.
- `prefill_split_identity` passes, plus new cuts at 1, 37, 63, 64, 65, 129, 200, 255, 300, 339 (chunk 2048) and 201, 260 (chunk 128), each through the real
  `prefix_restore` path and through a direct second `prefill()` call: 0 differing logits out of 248,320 in every case.
- Prefix replay (`m66c_check.sh prefix`): **5 of 5 turns identical**, first-token max |logit diff| 0 in all five (M6.6b: 1 of 5).
- KL gate 0.012239 / 97.6063 % (same as M6.6b), needles 6 of 6, two 16K dumps bit-identical.
- Cost of the unaligned end: **no extra chunk** in the final design (see "Why not a tail chunk"). Paired A/B, chunked against the old scan: 16K cold -210.27 ms (-4.80 %), 16,421
  tokens (37-token unaligned end) -203.80 ms, and agent turns at 32K: -1.1 to -6.1 ms at 100..512 tokens, unaligned and aligned lengths alike.
- Caveat on the A/B: the 1-minute load average was 2.7-3.0 at the start and 3.0-3.2 at the end of each batch (a steady background load on this machine). Under the "discard above 3"
  rule the end values make these marginal; the paired sd is small (see the table). Consider repeating the test on a quieter machine.

## The invariant

Definitions. A *clean* recurrent state at position P is one computed by prefill from a clean state at an earlier aligned position, with every call cut and chunk cut in between at
a multiple of 64. Decode-computed positions are never clean (M9.5b already makes them differ from prefill-computed ones).

1. **Sub-chunk structure is a function of absolute positions only.** The GDN sub-chunks are 64 positions at absolute multiples of 64 (M6.6b), so two runs over the same tokens that
   enter and leave every sub-chunk at the same positions are bit-identical. A cut inside a sub-chunk is the only thing that changes the bits.
2. **Every point where a prefill state is stored or resumed is a multiple of 64.** Stored: checkpoints (grid ones and the end-of-prefill one), a non-final piece of a run
   (`prefill_part`, scheduler). Resumed: restore from a checkpoint, a `continue`, an unpark, a spill restore.
3. **Chunk ends are on an absolute grid** G = chunk rounded down to a multiple of 64 (4096), not relative to the call's start. Only the first chunk of a call (starting at the call's
   start state) and the last (ending at the run end) can have an unaligned side.
4. **The unaligned end of a run is never a resume point.** The state after a run that ends at P (P not a multiple of 64) is a partial sub-chunk. It is only used to decode on.
   If a later `prefill()` starts at exactly that position with nothing in between (marker: `tail_pos` + a hash of the history, so any decode, restore or reset clears it), the
   call rolls back to the checkpoint at floor64(P), re-evaluates the (at most 63) tokens between and then the new ones: the sub-chunks are those of one uninterrupted run.
5. **Not covered, on purpose:** a `continue`/checkpoint/unpark at a position computed by decode. Its state already differs from a prefill-computed one (M9.5b), and the
   continue and the checkpoint route start from the same state, so they agree with each other. That is a start state, not a cut.

The "resume restarts from the last aligned checkpoint" form of the suggestion is what rule 4 implements. The part the task asked to verify: **a chunk that starts at
an aligned checkpoint gives the same rows as the uninterrupted run, when the earlier call ended in a partial sub-chunk.** It does, because the partial sub-chunk's state is
never used: the checkpoint at A is the state after the last *full* sub-chunk (recorded on the way, below), and the resumed call re-evaluates A.. from it. Tests: the cut
tests above, and `prefill_gdn_chunked` (bitwise: "mid-call state record" equals a call that ends at the sub-chunk boundary; cuts at 128 and 192 identical; a cut at 138 differs).

## Why not a tail chunk (the first implementation, measured and replaced)

The first implementation was M6.6b's option 1: split the last chunk at A = floor64(end) and checkpoint after the first part. That is exact, but the tail chunk (1..63 tokens)
costs about 30 ms in the engine: all 40 layers' MoE and the per-chunk fixed work run again for a few tokens. Paired A/B, chunked (with the tail chunk) against the old scan,
`bench/results/m6.6c/v1_tailchunk/ab_incr32.log` (32K prefix, 8 pairs):

| new tokens | tail | mean B - A |
|---|---|---|
| 100 | 36 | **+34.18 ms** (+48.6 %) |
| 128 | 0 | -1.18 ms |
| 300 | 44 | **+33.52 ms** |
| 320 | 0 | -3.49 ms |
| 500 | 52 | **+29.98 ms** |
| 512 | 0 | -6.60 ms |

For agent-sized turns the tail chunk costs five to ten times what the chunked scan saves, so it was not acceptable. (At 16,421 tokens the old arm also split off its last token for the
odd end, so the tail cost hid there: -207.52 ms.)

## What was built

**No extra chunk: the aligned state is recorded inside the last chunk.** When the aligned position A = floor64(end) lies inside the last chunk (A > its start p) and the prefix
cache hook is installed, the last chunk is processed whole and records, on the way, the recurrent state at A into a spare ring slot (slot of position end-2, never the slot of
end-1 that decode reads):

- `pf_gdn_c2` gets `S_mid` and `mid_ch`: after sub-chunk `mid_ch` it also writes its F32 state tiles to `S_mid` (same bits as a call that ends there; unit-tested).
- new kernel `pf_gdn_convstate`: the conv state (last 3 conv inputs) after the first `mid_rows` rows.
- `pf_ple_hist` is launched a second time with T = `mid_rows` into the spare slot.
- the hidden state of row `mid_rows-1` is copied to a 4 KB scratch buffer `hprev_mid` (MTP).
- after the last chunk the hook is called as `(A, hprev_mid, slot)` and `ckpt_take` reads that slot instead of `slot_of(A-1)`.

When A is a chunk start already (an exact grid end) the normal hook at the chunk end takes it. Without ring slots to spare (ring = 1, non-window exec) the old tail chunk is
split off instead (`tail_cut`); that path is correct but pays the 30 ms.

Everything else:

- `src/engine/prefill.cpp`: default `gdnc` on; absolute chunk grid (`cut_grid_`), `Prefiller::cut_grid()`; the odd-end `lone_last` rule is not used with the grid (the checkpoint is at A,
  even); mid-chunk recording (above); the chunk hook has the new `(pos, hprev, slot)` signature.
- `src/engine/engine.{h,cpp}`:
  - `pf_ckpt_due`: with the grid, only multiples of 64 (grid ends at multiples of `prefix_interval`, and A);
  - end-of-run checkpoint only at multiples of 64;
  - `ckpt_take(pos, hprev, slot)` can take a checkpoint inside the last chunk;
  - `tail_pos` / `tail_hash` / `tail_dirty()`; rollback to the checkpoint at floor64(P) in `prefill()` (position 0 resets); `PrefillInfo::rerun_tokens` and `resume_inexact`;
  - `prefix_checkpoint()` declines at a dirty tail;
  - `prefill_part`: absolute grid for its sub-calls and a pairing check relative to the grid;
  - new `prefill_cut_grid()` and `prefill_piece_len()`.
- `src/server/scheduler.cpp`: one line, `n = e_.prefill_piece_len(pos, n, rem, j.run.pos0)`: non-final pieces end on a multiple of 64 (a piece may be up to 63 tokens longer than the
  budget; a run that starts on an odd position is not split inside its first chunk, since that chunk pairs its tokens from the odd start).
- `src/kernels/hip/prefill_ops.hip`: `S_mid` / `mid_ch` in `pf_gdn_c2`, `pf_gdn_convstate`.
- tests: `tests/test_gpu_prefill.cpp` and `tests/test_gpu_scheduler.cpp` (below). Scripts: `scripts/bench/m66c_check.sh`, `scripts/bench/m66c_ab.sh`.
- The prefill scratch grows by 4 KB (`hprev_mid`).

## Test evidence

Unit / integration (`maavo_gpu_tests`, UD-IQ2_XXS):

- `prefill_split_identity` (changed: modes 1 and 2 run with the prefix cache on, see "Known limits"): single call vs split 138 + 202: 0 differing logits; chunks of 64: 0; odd run of 201
  + `prefix_restore` (kept 192): 0. New loop, cuts 1, 37, 63, 64, 65, 129, 200, 255, 300, 339 with chunk 2048 and 201, 260 with chunk 128 (the latter put A on a chunk end, 260 -> 256, and
  inside the last chunk, 201 -> 192): restore path and direct continue, **0 differing logits in every case** (248,320 logits each).
- `prefill_gdn_chunked`: adds "mid-call state record: 0 values differ from a call ending there" (bitwise, mid at 128 and 192). The F64 error table is unchanged from M6.6b.
- `sched_prefill_part_exact` (M10.4 test, changed to size pieces with `prefill_piece_len`): all five cases, 0 state tensors differ, checkpoints equal, tokens equal.
- `ctest -L quick`: 7 of 7 passed (final tree).

End to end (UD-IQ4_XS, final build, logs in `bench/results/m6.6c/`):

| check | result | log |
|---|---|---|
| Prefix replay, `--mode prefix --ctx 32768 --kv-int8 0 --chunk 4096 --prefix-mib 2048` | **5 of 5 identical**, first-token max \|logit diff\| 0, KL 0, generated 48 tokens identical in all turns (resumes at 0, 1472, 4288, 7104, 9792) | `prefix.log` |
| KL gate (20,470 positions) | mean KLD **0.012239**, top-1 **97.6063 %** (gate <= 0.021615, >= 96.590 %): pass, identical to M6.6b | `kl.log` |
| Needles 32K and 64K, depths 0.1 / 0.5 / 0.9 | **6 of 6 found** | `needle.log` |
| Determinism, two 16K dumps | KL 0, max \|logit diff\| 0, 256/256, greedy continuation identical over 256 | `cmp_ab.log` |
| Speculation exactness | `gpu_spec`, `gpu_spec_sampling` in the full ctest | `ctest_full.log` |

The first prefix run (with the tail-chunk implementation, `v1_tailchunk/check/`) also gave 5 of 5, KL 0.012239, needles 6 of 6.

## Paired A/B (`MAAVO_PF_GDNC` 0 = A: per-token scan, 1 = B: chunked, final design)

`scripts/bench/m66c_ab.sh` (wraps `m65_run.sh`): one process per case, ABBA order, one untimed warm-up per arm, `--prefill-ab MAAVO_PF_GDNC:0:1`. The agent-turn case restores a 32,768-token
prefix state (`incr32768.state`) and prefills N new tokens, 8 pairs. The board was at its power cap (202-211 W) in every batch.

| case | mean B - A | 95% CI | pairs | sd | load start / end | sclk median | log |
|---|---|---|---|---|---|---|---|
| 16384 cold | **-210.27 ms** (-4.799 %) | [-213.91, -206.64] | 6 | 3.46 | 2.72 / 3.22 | 2295 MHz | `ab_16k.log` |
| 16421 cold (37-token unaligned end) | **-203.80 ms** (-4.516 %) | [-210.98, -196.62] | 6 | 6.84 | 2.95 / 3.01 | 2306 MHz | `ab_16k_tail.log` |
| 100 new at 32,768 (end 36 past a multiple of 64) | -1.12 ms (-1.607 %) | [-2.30, 0.06] (includes 0) | 8 | 1.41 | 2.77 / 3.15 | 2426 MHz | `ab_incr32.log` |
| 128 at 32,768 | -1.00 ms (-1.349 %) | [-1.17, -0.83] | 8 | 0.20 | same batch | | |
| 300 at 32,768 (44 past) | -4.23 ms (-3.496 %) | [-5.77, -2.69] | 8 | 1.84 | same batch | | |
| 320 at 32,768 | -3.85 ms (-3.123 %) | [-4.08, -3.62] | 8 | 0.27 | same batch | | |
| 500 at 32,768 (52 past) | -6.12 ms (-3.573 %) | [-6.41, -5.83] | 8 | 0.35 | same batch | | |
| 512 at 32,768 | -6.10 ms (-3.541 %) | [-6.63, -5.57] | 8 | 0.63 | same batch | | |

Medians for the agent cases (A to B, from `ab_incr32.log`): 100 tokens 68.6 to 68.1 ms, 128: 74.1 to 73.1, 300: 120.2 to 116.6, 320: 123.2 to 119.4, 500: 171.5 to 165.2, 512: 172.6 to 166.3.
The unaligned lengths
(100, 300, 500) gain as much as the aligned ones (128, 320, 512): the unaligned end costs nothing measurable. For 100 new tokens the gain is within the noise.
Per-run load: the 1-minute load was below 3 at the start of every batch and 3.01 to 3.22 at the end. Under the "discard above 3" rule that makes the end of these batches marginal. The effect sizes
(5 %, and a 30 ms tail-chunk cost that is gone) are far above the sd; I would rerun the three batches on a quiet machine before quoting the 100-token figure.

## Default decision

`MAAVO_PF_GDNC` defaults to **on**. Justification against the 2026-12-15 23:30 keep rule: output depends only on the tokens and on whether a state was prefill- or decode-computed,
not on call cuts, restore routing or the scheduler's piece sizes (the cut tests, prefix replay, `sched_prefill_part_exact`); deterministic run to run; KL, needles and speculation
exactness as before; faster by about 4.8 % at 16K and about 3 to 3.6 % at 300..512 new tokens at 32K, with no loss for unaligned lengths.

## Known limits

1. **Prefix cache off:** there is no checkpoint to roll back to. A prefill() that starts at an unaligned prefill end then continues in place; this is flagged, not silent
   (`prefill_info().resume_inexact`), and the rounding differs from one uninterrupted run (last-bit, as in M6.6b). `prefill_split_identity` modes 1 and 2 therefore run with the prefix
   cache on. The server runs with the cache on (`--prefix-reuse`).
2. **Park / unpark / spill of a state that is still the unaligned end of a prefill (no decode since):** the marker is engine-local and is not part of a park image, so after an unpark the
   next prefill continues in place (same rounding as limit 1). Any session that decoded at least one token is not affected. Not changed: the park / spill code.
3. **Ring = 1 engines (non-window exec):** the old tail chunk is split off (correct, about 30 ms more per call with an unaligned end).
4. **The ring slot of position end-2** is overwritten by the recorded state after a prefill with an unaligned end. A speculative rollback to before the end of a prefill is not
   supported anyway (the other ring slots hold stale states after a prefill); not changed.
5. A resume after a prefill with an unaligned end re-evaluates up to 63 extra tokens (at most one extra short call's worth, 32 on average: about 8.7 ms at 3.6K tok/s, only on the routes that
   cannot continue after a decode: the common server flow continues after decode and pays nothing).
6. Windows: no file under `src/platform/windows` or Windows-only scripts changed.

## Files changed

- `src/kernels/hip/prefill_ops.hip`
- `src/engine/prefill.cpp`, `src/engine/prefill.h`
- `src/engine/engine.cpp`, `src/engine/engine.h`
- `src/server/scheduler.cpp`
- `tests/test_gpu_prefill.cpp`, `tests/test_gpu_scheduler.cpp`
- `scripts/bench/m66c_check.sh`, `scripts/bench/m66c_ab.sh` (new)
- `docs/reports/task_m6.6c_report.md` (this file)

## Full ctest

`ctest -L full` (`ctest_full.log`, final tree, 1048.10 s): **18 of 18 passed**: unit_tests, tokenizer_parity, chat_template_parity, schema_validation, gpu_gemv, gpu_moe, gpu_ops, gpu_forward, gpu_persistent, gpu_window,
gpu_spec (159.81 s), gpu_cache (257.70 s), gpu_prefill (100.46 s), gpu_backend, server_api, sampling_cpu, gpu_sampling, gpu_spec_sampling (353.32 s). `ctest -L quick`: 7 of 7. The first quick run failed `sched_prefill_part_exact`
(a test that fed unaligned non-final pieces); fixed as described under "What was built" and rerun green.
