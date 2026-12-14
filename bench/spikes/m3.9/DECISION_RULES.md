# M3.9 WMMA int8 verify tiles: decision rules (written before any WMMA tile was built or measured)

Written 2026-12-12 (after reading the M3.8 report and design_flat_verify.md, before any M3.9 code or measurement).
Conditions: UD-IQ2_XXS all resident, 60 workgroups of 256 threads, real engine buffers/weights, `phase_bench` isolated harness (M3.8), cold
condition (layers / expert windows rotate), medians of per-repetition times (400 repetitions), N = 1, 2, 3, 4 (and 8 for the tile alone, harness only).

Terms. `cur(N)` = time of the current (dot4) tile class in the harness at N; `wm(N)` = time of the WMMA tile class at N, same harness, same condition,
same code object build (both paths compiled in, selected by a macro, so the register budget is the one the monolith-like "full" object gives).
Noise floor of the harness `nf(N)` = max(range (max - min) of 5 repeat medians of the CURRENT tile at that N, 2% of its median); the 5 repeats are run
back to back inside one lock hold BEFORE any WMMA tile is measured, and are the only source of `nf`.

R1 (class adoption, the task's rule). A tile class is adopted when
    wm(4) <= 1.25 * wm(1)    AND    wm(1) <= cur(1) + nf(1).
    Dense classes: times as measured.
    MoE classes (gate/up, down): the bytes read grow with the expert union (U = 8 / 13 / 17 / 20 for N = 1..4), so a flat time is impossible by
    bandwidth. For them the first term uses time per union expert: (wm(4)/20) <= 1.25 * (wm(1)/8). The bytes are the same for cur and wm.
R2 (per-N adoption, declared in advance because both code paths exist per instantiation NT). A class that fails R1 only through its N = 1 term (or
    through its N = 4 term) may still be used for the set of N where wm(N) < cur(N) - nf(N) in the harness. Such an N is only switched on in the
    window kernel if R3 holds for it.
R3 (integration, whole pass). A WMMA path is default-on for an N only if, in the interleaved A/B against a baseline built the same session from the same
    sources (12 run-medians per N: 3 prompts x 4 repetitions, alternating variants run by run), its median is lower by more than the 0.2 ms noise
    floor, or lower by any amount with at least 10 of 12 paired run-medians in its favour. Otherwise it stays in the source, default off, for that N.
R4 (exactness). Logit hashes chat_1 f61d92e2c0a6f839, code_1 ccdc8f9e4a2efeb5, math_1 a873629f6b1f9175 for N = 1..4 identical, 0 mismatches, all
    12 ctests pass. A class that cannot be bit-identical is kept only if the 10-chunk KL gate passes (mean KL <= 0.021615, top-1 >= 96.590%) and the
    reason for the difference is stated.
R5 (UD-IQ4_XS types). IQ4_XS / Q4_K / Q5_K tiles are built only for classes that were adopted (R1 or R2) for the UD-IQ2_XXS types.
R6 (what counts as a result). Anything not measured is reported as not measured; a failed probe as "unavailable: <reason>". Estimates are labelled.
