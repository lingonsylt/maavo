# Review of V4 (r4): "fused hyper-connection phases" (hcf3), r4, independent reviewer, 2026-12-24
Reviewed: `V4/v4_final.patch` on main 8198fe4 (applies cleanly), binaries `V4/bin_fin2`.

## Verdict: ACCEPT AFTER FIXES, switch default off
- One small host fix (F1). It concerns only the pass after a grid-barrier timeout; I could not make it produce a wrong result.
- One sentence in the report to weaken (F2).
- No wrong logit was found in anything I ran.

## Findings, by severity

**F1 (low to medium, latent, fix before the switch becomes a default): RMS records of an aborted pass carry a tag that the next pass accepts.**
- `src/kernels/hip/hc_fused.h:15-17` says the tag differs from every record a reader can find. That is false after a pass that aborts in the first phase (layer 0 has no PLE, so its first phase is `W_A0A`).
- The abort paths clear only the control block (`src/engine/engine.cpp:2947` and `:5311`), not `xm_h`. The server catches the exception, resets and keeps serving. `reset_state` does not clear `xm_h` either.
- Measured with a real abort (abort flag set before the launch): afterwards 64 / 128 / 256 records (N = 1 / 2 / 4), i.e. all that the pass uses, hold tag 5a5a0004, the one the next pass waits for in layer 0.
- A reader that gets there before the writer would take the RMS of another token, without any message. The first phase is also where a grid that is not co-resident stops.
- Not observed: 0 of 360 passes after such an abort and 0 of 600 passes with planted foreign records differ from the reference. The writers win the race, but nothing guarantees it. I ran no positive control with a delayed writer, so "a reader would accept it" is from reading the code.
- Fix: clear the first 2048 bytes of `pgw.xm_h` next to the `hipMemset` of the control block in both abort paths, and correct the comment.

**F2 (low, claim): "the decode kernels are closer to the reference than before" is not shown** (`docs/reports/task_v4_report.md:3`).
- The two KL runs are correct and the fixed rule is met. But paired over the 10 chunks, fused minus default is -0.001702 mean KLD, 95% interval [-0.004335, +0.000931], and +0.26 points top-1 [-0.12, +0.64].
- Fused is worse in 5 of 10 chunks, on both measures. Chunks 6 and 7 make most of the difference.
- What the data supports: no sign of a loss. The upper end of the interval is above the 5% margin of the rule, which was set on the point estimate.

**F3 (note for the replay):** the fused arm is not bit-exact, so the arms will sample different tokens. `pair.py` refuses arms with different rounds. Decide the comparison beforehand (for example ms per round by window size with a fixed mix, over process pairs).

**F4 (nit): N = 1 gets a larger scratch,** 712 to 888 B per lane, VGPR spills 62 to 106. [ESTIMATE] about 11 MB more scratch if ROCm reserves it for 1920 waves; not measured. The multi-session object goes the other way (1252 to 428 B at N = 1).

**F5 (nit): messages.** With `MAAVO_SHELL_KERNELS=1 MAAVO_NO_SPEC_KERNELS=1` the refusal tells the user to set `MAAVO_SHELL_KERNELS=1`; the line before it gives the real reason. `--kl-window 0` or a negative value silently means 1.

## Claims
1. **Speed:** read in `V4/logs/s2.log` (6 pairs per mode, both batches valid, max load 2.78 / 2.61). Not recomputed, as agreed. The timed code is the delivered code (e51d95e2).
2. **Same kernels in the KL build: CONFIRMED.** `.text`, `.rodata` and metadata of all 41 objects of bin_fin equal those in bin_fin2, both fused text objects included. I also compiled the five fused objects from the patch: identical to bin_fin2.
3. **One result for every N and for multi-session passes: CONFIRMED** in the author's logs and in my own runs below.
4. **Off by default: CONFIRMED.** All 39 other objects equal V6's build. With the switch unset the host picks the same object names. What remains when off: five more embedded objects (6,361,288 bytes) and their compile time.

## What I ran (GPU, no timing)
| Test | Result | Raw |
|---|---|---|
| Random windows N = 1..4 with wrong drafts and rollbacks, UD-IQ2_XXS: 326 passes, 157 rollbacks | 528 of 528 rows bit-identical to sequential N = 1 | `ja.log` |
| **Image kernels forced on plain text** (the author's open point): 317 passes, 147 rollbacks | 526 of 526 rows bit-identical to the text kernels | `ja.log` |
| Both of these with the switch off (control) | 0 rows differ | `ja.log` |
| Grids of 60, 52, 40 and 33 workgroups, N = 1 and 4, chat_1, UD-IQ4_XS | one hash, 821bf1b591549dda | `jb.log` |
| 24 expert slots per layer, 52 workgroups, N = 1..4 | the same hash | `jb.log` |
| Full KV: ctx 131072, prompt 130920, N = 1..4 | one hash, d6175de54fccfb91, 144 positions | `jb.log` |
| Pass after a real abort; pass with planted records | 0 of 360 and 0 of 600 differ | `ja.log`, `jc.log` |

The image and abort tests use the delivered code objects in a test binary of mine with three host hooks (`harness_engine.diff`, `test_gpu_r4.cpp`).

## The objections
- **Grid size and N:** holds. A partial always covers the same 128 channels and is summed in one wave; the 16 partials are added in a fixed order in both places. The grid only decides which wave does it. 40 and 33 workgroups also cover waves with more than 10 rows. The 32K hashes of h and m differ with today's kernels as well; I did not trace that difference.
- **"By construction" is too strong for N:** each N is compiled separately and the compiler may contract multiply-adds differently. The hashes show that it does not matter in these objects. Repeat them after a compiler change.
- **Records:** value and tag are one aligned 64-bit atomic (`global_load_b64 ... glc` in the disassembly), so no torn read and no ordering against other data is needed. Within a pass, across passes, with changing N and across sessions, the previous writer of a slot always used another tag. Records are zeroed at engine open. Only the abort case (F1) breaks this.
- **Removed barrier:** nothing reads early. The fused phase writes the other H buffer, the partials, `scl` and the records; the up phase reads them after the grid barrier, which invalidates gl0 and gl1. The inject values in `zb` are now written one phase later, and their first reader is the next half layer. No other code uses `xq_h`, `xm_h` or `scl`.
- **Buffers:** the partials fill `xq_h` exactly (65,536 B); records and inject partials use 5,120 of the 16,384 B of `xm_h`.
- **Extreme values:** same epsilon and formula for the RMS, so a zero stream behaves as before. Inf and NaN spread as in the int8 path. By reading only.
- **Prefill against decode arithmetic:** unchanged in kind. After a rollback the windows recompute, with the same bits (tested). Argmax differences against the generating run are 2 / 2 / 0 (chat, code, math) fused and 2 / 1 / 2 default, so no sign of a wider gap.
- **Selection:** all five objects or none, each refusal logged. The real abliterated and IQ3 files are in the author's log. Image kernels load later but use the names fixed at open.
- **Spills, LDS:** the report's numbers for the shell object are right. LDS equals the matching default object, plus 0 to 8 B.

## Not checked
- Server replay, any speed, a run with a screen attached.
- KL beyond 4096 tokens of context, and KL of the image and multi-session objects themselves (same bits as the text kernels where tested).
- Image kernels against text kernels beyond position 135 or on UD-IQ4_XS.
- An abort in the middle of a multi-session pass; the CPU tests and the full ctest.

## Reproduce
`ja.sh`, `jb.sh`, `jc.sh` (GPU jobs), `text.sh DIR_A DIR_B` (object compare; results `text_*.txt`), `klrow.py` (KL per chunk).

## After the review

- F1: `Engine::Impl::clear_aborted_window` and `round_abandon` clear the records after every aborted window pass (single session, several sessions, fused round, phase_bench). `spec_round_error_recovers` now also starts window passes with the abort flag set, on the fused and the ordinary path, and checks that no record is left and that the next request gives the same tokens and state.
- F2: the sentence in the report was weakened.
- F3: the before/after measurement compares ms per token over whole sessions, not equal rounds.
- F4 and F5: accepted as they are.
- `spec_round_error_recovers` passes with the switches off and on (15 cases each, `bench/results/vp26/merge/fin1.out`). The five fused code objects are byte-identical before and after the comment change. The full ctest of the merged build with all switches on passed 25 of 25 just before this host fix (`merge/full_ctest.out`).
