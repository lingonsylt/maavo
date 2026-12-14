# M3.8 attribution: decision rules (written before any attribution number was measured)

Written 2026-12-12, before `phase_bench` existed as a built code object and before any run of it. The rules follow section 5.2.B of
`docs/reports/design_flat_verify.md`, made quantitative where that text said "much". Conditions: UD-IQ2_XXS all resident, 60 workgroups,
real engine buffers and weights, N = 1..4, medians of per-repetition times.

Terms. `mono(N)` = per-phase time in the real kernel (`--prof`, WG 0 stamp deltas, M3.7 barrier, us per phase instance, the barrier is included).
`iso_cold(N)`, `iso_hot(N)` = the same phase code looped alone in `phase_bench.hip` with the same barrier between repetitions;
cold = the weights of the phase rotate through all layers of the model (working set above the 64 MiB Infinity Cache; phases with a small working
set are additionally run in flush mode), hot = the same layer's weights every repetition. `loads(N)` = cold with the arithmetic removed (raw loads
folded by xor into the accumulators), `cres(N)` = weights aliased to 8 rows (cache resident), the arithmetic stays.

D1. Monolith effect on a dense phase class (qkvz, ssm_out, qsa q/k/v/idx, qsa o, hc down, hc up, router, shared gate/up).
    If iso_cold(2) <= 1.05 * iso_cold(1) AND mono(2) > 1.15 * mono(1): the growth is a monolith effect (spills, layout, I-cache, fixed cost): option 7 (split the
    monolith for the dense classes) is justified for that class.
    If iso_cold(2) > 1.05 * iso_cold(1): the growth is in the tile code itself (latency x rounds, two-term arithmetic), not in the monolith; option 7 is not justified by it.
    Otherwise (mono growth <= 15%): nothing to explain.
D2. Cold ramp. If iso_hot(2) <= 0.85 * iso_cold(2) for a phase class: the cold DRAM ramp is worth 15% or more of that phase and a cross-phase prefetch trial
    (option 9) is justified for the class. Otherwise option 9 is dropped for that class.
D3. MoE gate/up and down structure. The global-to-LDS load does not exist on gfx1101 (step 1.1), so the LDS landing ring of option 5 cannot be built; a
    producer-wave ring costs VGPRs and was not built. Rule for the existing tile code: effective rate of `loads(N)` for gate/up = U * 540672 B / loads(N).
    >= 450 GB/s at N=2..4: the structure streams close to the bound, option 5 is dropped. < 450 GB/s: a structure loss exists; it is reported to M3.9 with its size
    (it is not fixed in M3.8).
D4. Compute exposure. cres(N)/iso_cold(N) >= 0.8 means the phase is compute/latency bound, not DRAM bound (fewer calls per wave and pipelining are the levers);
    loads(N)/iso_cold(N) >= 0.8 means it is load bound.
D5. Tile quantisation. A layout change whose round count (audit table) rises is only worth building if the measured saving of the removed phase is larger than
    (extra rounds / rounds) * iso_cold of the phase it lengthens; the fused-GQ gate/up layout (32-row groups: 12 / 16 / 20 / 24 rounds against 9 / 14 / 19 / 22)
    is checked with `GU_GROUPED` (grouped order, no quantisation) against the GQ phase time before the fusion is built.

Whole-pass keep rule for every change in C (task text and design 5.3): interleaved A/B against a baseline built the same session from the same sources,
12 run-medians per N (3 prompts x 4 repetitions); a change is kept for an N if its median is lower by more than 0.2 ms, or lower by any amount with at
least 10 of 12 paired run-medians in its favour; otherwise it is switched off for that N.
