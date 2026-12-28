# M10.0: Concurrency design for maavo-server

Status: design only. CPU analysis only.
Date: 2026-12-16. Scope: serve 2 to 4 concurrent coding agents on one RX 7800 XT
with Qwen4-35B-A3B UD-IQ4_XS, without lowering C=1 speed (D8).

Tags follow the plan:

- **[MEASURED]**: a number from a report or log; the source is cited.
- **[DERIVED]**: arithmetic from cited numbers or from the code; the arithmetic is shown.
- **[ESTIMATE]**: a model output or a judgement; the inputs are named.
- **[OPEN]**: unknown; the measurement that settles it is named.

The analysis scripts named in Appendix B ran on the CPU in this agent's scratchpad. That
directory is temporary. Appendix B gives every formula and input, so the numbers can be
reproduced without the scripts.

---

## 0. Summary

**The problem today is the prefix cache, not the decode rate.**
- The prefix cache keeps one timeline (`prefix_restore` computes the LCP against the single
  history, `src/models/qwen4/engine/engine.cpp`).
- When two agents alternate, each request whose history is not the last one re-prefills its
  whole prompt. For this workload that is 30K to 58K tokens, or 9.6 to 18.5 s at the
  benchmark's 3,138 tok/s (32K) [DERIVED, §1.3].
- In production, at depth 30 to 50K, prefill ran as slowly as 695 tok/s
  (PERF_AUDIT_2026-12-15 §163). A switch can then cost more than a minute.

**Key decisions:**

1. **Sessions first, kernels second (M10.2).**
   - What it adds:
     - a session table;
     - exact park and unpark of a session's state to pinned host memory (the M7.5
       `save_state` precedent);
     - request-to-session routing by longest prefix match.
   - Kernels: none change.
   - Effect: an agent switch drops from a 9.6 to 18.5 s re-prefill to an unpark of about
     38 ms for a 58K int8 session [DERIVED, §4.1].
   - This is the largest practical win. It holds even if batching is never built.
2. **Batched decode as a multi-sequence window (M10.3).**
   - One persistent-window pass carries tokens from up to 4 sessions. Each token carries a
     (session, position) pair, and each session has a descriptor: KV page table, GDN ring
     base, MTP hidden.
   - Every per-token computation is unchanged, so the batched outputs are bit-identical to
     per-session passes. That is a testable acceptance criterion.
   - The weights (expert union, dense projections, head) are read once per pass for all
     sessions. That is where the gain comes from.
3. **Speculation inside the batch.**
   - With the existing N ≤ 4 window: C=2 runs k=1 per session (N=4); C=3 and C=4 run k=0
     (N=3, 4).
   - A token-group N ≤ 8 variant (M10.5) is built only if a phase benchmark shows that the
     cost of N=5..8 passes leaves a gain. The model band (§2.6) shows k=1 at C=4 ranging
     from slightly worse to 19% better than k=0.
4. **Prefill is never mixed into decode passes.**
   - A window token costs 2.1 to 3.5 ms, while a batched-prefill token costs 0.30 ms
     (§3.2).
   - Prefill runs in chunks that alternate with decode passes:
     - decode goes first;
     - a waiting prefill has a bounded wait;
     - prefills are ordered by shortest remaining work;
     - a 50/50 time share starts once the bound is hit;
     - chunks are 1024 tokens while decoders are active and 4096 otherwise.
5. **Memory.**
   - One page-table KV pool for secondary sessions. Pages are 1024 positions × one layer,
     carved from expert-slot rows.
   - The *primary* session keeps today's contiguous layout, so the unchanged C=1 kernels
     run on it.
   - Inactive sessions are parked: VRAM → pinned host → NVMe.
   - Two capacity add-ons:
     - (a) idxraw kept on the host only;
     - (b) the inventive part: a **sparse-attention KV block cache**. QSA reads only the
       top-k selected blocks, so only pooled keys plus a cache of recently selected K/V
       blocks need to sit in VRAM. Misses are served zero-copy from pinned host. This
       is exact.
   - Plus cross-session prefix page sharing (refcounted, page-aligned).
6. **C=1 protection.**
   - With the flag off, the C=1 code objects are byte-identical (ISA diff test).
   - With the flag on and one active session, that session is the primary and runs the
     existing kernels. Idle sessions are parked, which returns their slots to the expert
     cache.

**Expected numbers** (model, 32K depth, M5.5 T0 acceptance; §2.6 has the derivation and
the T0.7 column; all are [ESTIMATE]):

| | per agent tok/s | aggregate tok/s | vs ideal time-slicing (per agent) |
| --- | --- | --- | --- |
| C=1 (model) | 126.7 | 126.7 | 1.00 |
| C=2, k=1 each (N=4) | 79.5 to 85.6 | 159.0 to 171.3 | 63.3, so 1.26 to 1.35× |
| C=2 with the extra expert-miss stall at 162 slots | 78.0 to 83.9 | 156.1 to 167.8 | 1.23 to 1.33× |
| C=4, k=0 each (N=4) | 43.9 to 48.2 | 175.8 to 192.7 | 31.7, so 1.39 to 1.52× |
| C=4, k=0, with the miss stall at 162 slots | 41.2 to 44.9 | 164.7 to 179.7 | 1.30 to 1.42× |
| C=4, k=1 each (N=8, needs M10.5) | 43.3 to 57.4 (41.8 to 54.7 with the stall) | 173.3 to 229.7 | 1.37 to 1.81× |

"Ideal time-slicing" means C=1 speed divided by C, with free switches (that is, after
M10.2). Against today's server, where a switch re-prefills, every concurrent case is far
better than the table shows.

If the verify pass gets flatter (audit finding A, M7.14), the concurrency gains grow: with
verify growth halved, C=2 reaches 100.8 to 110.9 per agent and C=4 k=1 reaches 61.4 to
82.4 (§2.7).

**First three implementation tasks:**
- **M10.1:** measurements and a replay harness (§7).
- **M10.2:** sessions, park and unpark, prefix routing.
- **M10.3:** the multi-sequence window kernel for N ≤ 4, with bit-exactness against
  per-session passes.

---

## 1. Workload and facts

### 1.1 Observed workload (one agent, from the server journal, as given in the M10.0 brief)

- Prompts grow to 58K tokens.
- Each turn reuses 30 to 57K tokens and adds 60 to 8,000 new tokens.
- Outputs are 20 to 1,050 tokens, often tool calls.
- Sampling: T=1.0, top_k 20, top_p 0.95.

The decode share of a turn is small next to its prefill share when the prefix is missing,
and comparable to it when the prefix hits:
- 8,000 new tokens at 3,138 tok/s is 2.55 s [DERIVED].
- 1,050 output tokens at about 100 tok/s is about 10.5 s [ESTIMATE, from the production
  decode range 96 to 115 tok/s, PERF_AUDIT].

### 1.2 Measured engine facts used here

| Fact | Value | Source |
| --- | --- | --- |
| Window pass, N=1..4, depth 4K | 9.896 / 13.411 / 16.701 / 18.782 ms | M7.8 ab_final [MEASURED] |
| Window pass, N=1..4, depth 32K | 10.209 / 13.905 / 17.373 / 19.716 ms | M7.8 ab_final [MEASURED] |
| MTP draft, per round at fixed k=1/2/3 | 0.7035 / 1.209 / 1.7235 ms (median of 12 prompts) | M5.5 final_t0 [MEASURED] |
| Tokens per round, T0, k=1/2/3 | 1.7895 / 2.2990 / 2.7155 | M5.5 final_t0 [MEASURED, median of 12] |
| Tokens per round, T0.7, k=1/2/3 | 1.7494 (= 1 + a1 from the k=2 runs, derived) / 2.3180 / 2.5330 | M5.5 final_t07 |
| Prefill, 4K / 16K / 32K | 3,321.9 / 3,192.4 / 3,138.0 tok/s | MASTER_PLAN l.910 [MEASURED] |
| Prefill in production | 695 to 2,950 tok/s; 1,074 / 956 / 695 at depth 30 to 50K | PERF_AUDIT l.163 to 164 [MEASURED] |
| Prefill chunk 2048 vs 4096 at 16K | 3,026.5 vs 3,189.8 tok/s | M6.3 [MEASURED] |
| Expert slots per layer at 4K / 32K / 128K context | 189 / 181 to 182 / 161 to 162 | M7.2 [MEASURED] |
| Slot row pitch (one slot in each of 40 layers) | about 66.7 MiB | M7.2 / M7.4c |
| Host to GPU, pinned | 24.4 GB/s (1.78 MB), 28.4 GB/s (256 MiB); 4 KiB in 10.1 µs | MASTER_PLAN hardware table [MEASURED] |
| NVMe, O_DIRECT, QD1 | 3.49 GB/s sequential; 1.78 MB random 620 µs p50 | same [MEASURED] |
| Host RAM | 30.4 GiB visible; engine peak 22.7 GB, of it 17.5 GB pinned store | MASTER_PLAN l.92, l.922 [MEASURED] |
| VRAM read | 616 GB/s | MASTER_PLAN l.289 [MEASURED] |
| Expert miss rate, single stream (M4.1b) | 0.348 to 2.674 misses per token-eval (spec); 0.99 to 2.90 (plain) | M4.1b §3, §3.1 [MEASURED] |
| Cost of one miss over zero-copy | about 61 µs | PERF_AUDIT §G; = 1.704 MB / 28 GB/s = 60.9 µs [DERIVED] |

### 1.3 Today's two-agent cost

- Re-prefill per switch:
  - 30,000 / 3,138 = 9.56 s, and 58,000 / 3,138 = 18.48 s [DERIVED].
  - At the production low of 695 tok/s: 58,000 / 695 = 83.5 s [DERIVED].
- The server serves one generation at a time (ticket FIFO, `ApiServer::acquire_slot`). A
  second agent therefore also waits for the whole turn of the first.

---

## 2. Batched multi-sequence decode

### 2.1 Principle and exactness

The window kernel (`decode_window_n1..n4`, `ns1..ns4`) already evaluates N tokens per
pass, and every per-token result is bit-identical to a sequential pass:
- Each token's arithmetic depends only on its own inputs, its position, and the state its
  predecessors wrote (M3.4; M7.8 exactness checks).
- Within a pass, the tokens share only:
  - (a) weight reads;
  - (b) the MoE expert union (token masks keep each token's sum to its own experts);
  - (c) barriers.

A pass whose tokens come from different sessions is therefore a verify window with a
different addressing rule.

If the address of every state access is computed from (session, position) instead of
(pos0 + n), the outputs are bit-identical to running each session alone. The only
reductions are per-token reductions, which do not change. This gives a strong, cheap test
(§7, M10.3).

### 2.2 Per-token sequence slot (data structures)

Per-pass token table `PTokenW` (today `{pos0, ntok, want_head, want_logits, prof}`;
`src/models/qwen4/kernels/window_params.h`) becomes per-token:

```
struct PTokSeq {          // one per window token, N <= kWMaxB
  int32 sid;              // session descriptor index 0..kMaxSess-1
  int32 pos;              // absolute position of this token in its session
  int32 j;                // index of this token inside its session's run (0..w_s-1)
  int32 flags;            // want_logits, want_head, is_last_of_session
};
```

Per-session descriptor (device, rewritten only when the session's layout changes):

```
struct PSessDesc {
  // GDN / conv state: ring of R snapshots; slot = (pos + R - 1) % R as today, R per session
  float*  gdn_S_base;     // [30 layers][R][32][128][128] fp32
  float*  gdn_conv_base;  // [30 layers][R][CD*3] fp32
  int32   R;
  // KV: either contiguous (primary) or paged
  int32   paged;          // 0 = primary layout, the existing per-layer base pointers
  uint32  page_tab_off;   // offset into a global page-table array [layer][page] -> page index
  // MTP
  _Float16* mtp_hidden;   // last trunk hidden for the MTP head (32,768 B)
  int32   mtp_pos;
};
```

| State | Today | With sessions | Bytes per session |
| --- | --- | --- | --- |
| GDN S + conv (30 layers) + PLE history | `PLayer.gdn_S`, `gdn_conv`, `ple_hist`, ring kRing=5 | ring base per session; R = 5 for the primary, R = k_max + 2 for secondaries | snapshot 30 × (2,097,152 + 98,304) + 294,912 = 66,158,592 B = 63.09 MiB per ring slot [DERIVED, ring allocation `take(ring*NV*128*128*4)`, `take(ring*CD*3*4)`]; R=3 / 4 / 5: 189.28 / 252.38 / 315.47 MiB |
| KV, 11 QSA layers (10 trunk + MTP) | `Kc, Vc, Ks, Vs, idxraw, pooled`, contiguous `[pos]` | primary: unchanged; secondary: page table | int8: 1,352 B per position per layer (K 512 + V 512 + Ks 4 + Vs 4 + idxraw 256 + pooled 64), 14,872 B for 11 layers; F16: 26,048 B [DERIVED, `kv_buf_bytes`] |
| Rollback | ring slot = pos mod R | same, per session | included in the ring |
| MTP | one hidden, one MTP KV (layer 11 above) | per session | hidden 32,768 B |
| Sampler state | host RNG per request | per session | negligible |

Cross-checks:
- M7.1's F16 state of 3579 MiB at 131,072 positions minus the 315.5 MiB ring gives
  26,054 B per position, against 26,048 from the formula.
- int8 without MTP: 10 × 1,352 = 13,520, against M7.1's 13,528 [DERIVED].

The KV format stays engine-wide, fixed at open (`kv_int8 = -1` means int8 iff
max_ctx > 65,536; `engine.cpp:1350`). Sessions never mix formats, so exactness against the
per-session run holds.

### 2.3 Kernel changes per phase

The phases are those of `decode_window.hip` and `window_common.h`.

| Phase | What it does today | Change |
| --- | --- | --- |
| PLE / embed | per-token rows | none (token ids are per token already) |
| A0, A2 (norms, dense projections) | per-token GEMV over N tokens, weights read once | none: this is the batching gain |
| G2 `gdn_head_win` (GDN step) | 32 heads on WGs 0..31; tokens of the window stepped in order, state in ring slot `(pos0+n+kRing-1)%kRing` | the state pointer comes from `desc[sid]` and the slot from `tok.pos` and `desc.R`. The ordering chain runs only between tokens of the same session. Units (session, head) are spread over the 60 WGs. At C=2 that is 64 units on 60 WGs, so two waves of w steps, instead of one wave of N = 2w steps. G2 cost is therefore at most that of a same-N window [ESTIMATE; no gain assumed in the model] |
| Q2 `qsa_prep_task` | writes K/V/idxraw/pooled at `Ly.Kc[pos*512+...]` | write address = `kv_addr(sid, layer, pos)`: primary → today's formula; paged → `page_base[pt[layer][pos>>10]] + (pos & 1023) * row` |
| Q3 scores, Q4 top-k | pooled keys over `[0, pos)`; window positions `p >= pos0` read from `Ik` | the window-local shortcut must become "same session and p within this pass's run of that session"; other reads go through `kv_addr` |
| Q5 split-K attention | units (token, group, chunk), S=30; plan depends on position only | none in the plan; addresses through `kv_addr`. Paged: a chunk never crosses a page if chunk sizes divide 1024 [OPEN: check the S=30 split sizes in M7.3] |
| T (top-8), GU `build_union`, GQ, DN | union across window tokens with token masks | none; the union now spans sessions (cross-session union, §2.6) |
| HEAD | per-token logits for `want_logits` tokens | none |

`kv_addr` adds one table lookup per (token, layer, block range). With 1024-position pages
and blocks of 4 positions, the lookup is amortised over 256 blocks. Its cost is [OPEN],
measured in M10.1 with a phase benchmark of a paged variant.

The primary session runs through the same kernel with `paged = 0`, so a pass may mix the
primary with paged secondaries.

### 2.4 Window size: N ≤ 4 today, and N > 4

- The kernel is at the 256-VGPR cap with 200 / 848 / 688 / 296 B of scratch for N=1..4,
  and 181 to 249 KB of code against a 32 KB I-cache (design_flat_verify.md [MEASURED]).
- N > 4 therefore cannot simply widen the per-thread arrays. The plan is a **token-group
  loop**: phases with per-token register state (GEMV accumulators, MoE token masks) loop
  over groups of NT ≤ 4 tokens with the existing inner code. Weights stay hot in L2/MALL
  between groups but are re-issued.
- Cost model for N > 4: T(N) = T(4) + (N − 4)·d, with d between T4 − T3 (2.081 ms at 4K,
  2.343 ms at 32K) and T2 − T1 (3.515 / 3.696 ms) [ESTIMATE].
- WMMA (matrix cores) becomes plausible at N ≥ 8 tokens per GEMV: the dense projections
  turn into 8- to 16-column GEMMs. This is a study item (M10.5) with a `phase_bench`
  measurement, not an assumption.

### 2.5 Speculation combined with batching

- **Each session drafts with its own k_s.** One window holds each session's
  (1 + k_s) tokens; N = Σ (1 + k_s).
- **Batched MTP.** `decode_mtp` processes one token per step (about 250 µs per step,
  21 barriers; M5.2 [MEASURED]).
  - A batched MTP kernel takes a per-token session table, like §2.2.
  - Step 0 runs every session's catch-up rows. Each session has 1..k_s+1 accepted
    tokens, at most `kMaxCatch` = 8 each.
  - Steps 1..max_s k_s run the chained drafts of the sessions that still want a draft at
    that step.
  - Weights are read once per step. The draft cost of a round therefore lies between the
    largest single-session draft (best case) and the sum over sessions (worst case). The
    model (§2.6) uses this band.
- **Batched sampler.**
  - Today the GPU sampler is a separate cooperative launch, about 0.5 ms per plain draw
    (M5.3 [MEASURED]).
  - The batched sampler takes R rows with per-row parameters (T, top_k, top_p, seed).
  - Verify per session: accept the longest prefix, then roll back per session (ring slot
    per session).
- **Joint draft controller.**
  - Extend `DraftController` (`src/models/qwen4/engine/spec.h`) from a per-stream k choice to
    choosing (k_1..k_C) that maximise Σ_s E_s(k_s) / (T(N, U) + draft(k)).
  - E_s is the session's running acceptance estimate. T(N, U) comes from a measured table
    plus the union term.
  - With N ≤ 4 the choice space is tiny: C=2 gives k ∈ {0,1}², C=3 and C=4 give k = 0.
  - The controller also decides when a session whose acceptance has collapsed should drop
    to k=0, so it does not tax the others.
- **N > 4 variants are needed only for k ≥ 1 at C ≥ 3.** The model says this is worth
  1.0 to 1.19× at C=4 (§2.6), so it is gated on measurement (M10.5).

### 2.6 Throughput model and expected numbers

Model (Appendix B.1):

- round time T_round = T(N) + m·ΔU + draft;
- per-session rate = E(k) / T_round;
- aggregate = C·E(k) / T_round.

Inputs:
- T(N) is the M7.8 pass time.
- ΔU = the cross-session expert union minus a same-sequence window of the same N. The
  measured T(N) already contains the same-sequence union.
  - The unions are taken from the M2.3 F32 routing corpus: 10 sequences × 4096 tokens ×
    40 layers × top-8, `bench/results/m2.3/ref-f32/routing.{bin,json}` [DERIVED].
  - Union per layer, C different sequences each contributing a window of w consecutive
    tokens (mean of 40 layers):

    | C | w=1 | w=2 | w=3 | w=4 |
    | --- | --- | --- | --- | --- |
    | 2 | 15.02 | 21.64 | 27.32 | 32.05 |
    | 3 | 21.39 | 30.68 | 38.54 | 44.40 |
    | 4 | 27.09 | 38.56 | 47.68 | 55.83 |

  - Same sequence, n consecutive tokens, n = 1..8: 8.00, 11.73, 14.87, 17.60, 19.88, 22.14,
    24.32, 26.10.
  - The spec unions measured on the GPU are about 1.29 to 1.33× the corpus excess over 8
    (M3.6 measured unions 12.91 / 16.91 / 20.29 for N=2..4: (12.91−8)/(11.73−8) = 1.316;
    (16.91−8)/(14.87−8) = 1.297; (20.29−8)/(17.60−8) = 1.280) [DERIVED]. The model uses
    corpus values; the slope band m absorbs this.
- m, the cost per added union expert per pass, lies in [0.110, 0.320] ms.
  - Low end: 1.704 MB × 40 layers / 616 GB/s = 0.1106 ms.
  - High end: all MoE phase growth from N=1 to N=3 in the M7.8 census, attributed to the
    union: GU+DN 4,578.4 − 1,734.4 µs over ΔU 8.9 = 0.320 ms [DERIVED, ESTIMATE as a band].
- N > 4: §2.4.
- Best case = (m low, d = T4−T3, draft = the largest single draft).
- Worst case = (m high, d = T2−T1, draft = C × single draft).
- Calibration: the model's C=1 at 4K T0 is 132.4 tok/s, against the measured short-prompt
  spec of 137.24 (M5.5 run5).

**Results at depth 32K** (per-session tok/s; [ESTIMATE]):

| C | k each | N | round ms | per session T0 | per session T0.7 | aggregate T0 | ideal time-slicing per session (T0) | ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 4 | 21.44 | 126.7 | 124.7 (k=2) | 126.7 | 126.7 | 1.00 |
| 2 | 0 | 2 | 14.27 to 14.95 | 66.9 to 70.1 | 66.9 to 70.1 | 133.7 to 140.2 | 63.3 | 1.06 to 1.11 |
| 2 | 1 | 4 | 20.90 to 22.51 | **79.5 to 85.6** | 77.9 to 83.8 | 159.0 to 171.3 | 63.3 | 1.26 to 1.35 |
| 2 | 2 | 6 | 26.19 to 31.20 | 73.7 to 87.8 | 74.3 to 88.5 | 147.4 to 175.6 | 63.3 | 1.16 to 1.39 |
| 3 | 0 | 3 | 18.07 to 19.41 | 51.5 to 55.3 | 51.5 to 55.3 | 154.5 to 166.0 | 42.2 | 1.22 to 1.31 |
| 3 | 1 | 6 | 26.05 to 31.95 | 56.0 to 68.7 | 54.6 to 67.1 | 168.0 to 206.1 | 42.2 | 1.33 to 1.63 |
| 4 | 0 | 4 | 20.76 to 22.76 | **43.9 to 48.2** | 43.9 to 48.2 | 175.8 to 192.7 | 31.7 | 1.39 to 1.52 |
| 4 | 1 | 8 | 31.17 to 41.31 | 43.3 to 57.4 | 42.3 to 56.1 | 173.3 to 229.7 | 31.7 | 1.37 to 1.81 |
| 4 | 2 | 12 | 41.34 to 58.97 | 39.0 to 55.6 | 39.4 to 56.1 | 155.9 to 222.5 | 31.7 | 1.23 to 1.76 |

At depth 4K, T0:
- C=2 k=1: 83.0 to 89.7 per session.
- C=4 k=0: 46.0 to 50.5.
- C=4 k=1: 45.0 to 61.3.

The full grid is in Appendix B.1.

**Reading:**
- C=2 should run k=1 per session. k=2 (N=6) has a wider band with an upper end only
  2.6% higher (87.8 against 85.6), so N ≤ 4 is the right first target.
- At C=4, k=1 (N=8) beats k=0 only if N=5..8 passes cost near the best-case slope. That
  is the M10.5 gate.
- Even at the worst corner, every batched case beats ideal time-slicing per session, by
  1.06× to 1.81×.

The absolute numbers inherit the gap between benchmark and production: production decode
is 96 to 115 tok/s at T=1.0 (PERF_AUDIT), against the model's C=1 of 124.7 (T0.7). The
ratios are more robust than the absolutes. Acceptance at T=1.0 is [OPEN] (M10.1 item 3).

### 2.7 Sensitivity: a flatter verify pass multiplies the gain

Halving the per-pass growth above N=1 (F=0.5; the target of audit finding A / M7.14) gives,
at 32K T0 [ESTIMATE, Appendix B.1]:

| C | k | per session | aggregate |
| --- | --- | --- | --- |
| 1 | 3 | 162.7 | 162.7 |
| 2 | 1 | 100.8 to 110.9 | 201.6 to 221.7 |
| 4 | 0 | 55.5 to 62.5 | 222.2 to 249.9 |
| 4 | 1 | 61.4 to 82.4 | 245.4 to 329.5 |

Concurrency and the flat-verify work multiply each other. Both should stay on the plan.

### 2.8 Expert cache under concurrency (misses)

- With C sessions interleaved, the expert working set grows and the slots per layer shrink
  as KV grows (§4).
- Simulation: LFU with decay (half-life 125 selections), on the M2.3 routing corpus, 10 of
  40 layers, chunks interleaved token by token. Appendix B.2.
- Hit % / misses per token (40 layers) / misses per pass of C tokens:

  | Slots | C=1 | C=2 | C=3 | C=4 |
  | --- | --- | --- | --- | --- |
  | 189 | 99.594 / 1.30 / 1.30 | 99.307 / 2.22 / 4.44 | 98.898 / 3.53 / 10.58 | 98.893 / 3.54 / 14.17 |
  | 180 | 99.465 / 1.71 / 1.71 | 99.083 / 2.93 / 5.87 | 98.565 / 4.59 / 13.78 | 98.541 / 4.67 / 18.68 |
  | 170 | 99.294 / 2.26 / 2.26 | 98.785 / 3.89 / 7.78 | 98.120 / 6.02 / 18.05 | 98.082 / 6.14 / 24.55 |
  | 162 | 99.125 / 2.80 / 2.80 | 98.508 / 4.77 / 9.55 | 97.703 / 7.35 / 22.05 | 97.656 / 7.50 / 30.00 |
  | 140 | 98.502 / 4.79 / 4.79 | 97.476 / 8.08 / 16.15 | 96.201 / 12.16 / 36.47 | 96.101 / 12.48 / 49.91 |
  | 130 | 98.114 / 6.04 / 6.04 | 96.847 / 10.09 / 20.18 | 95.282 / 15.10 / 45.29 | 95.168 / 15.46 / 61.85 |

- Sanity check against hardware: C=1 at 189 slots gives 1.30 misses per token, inside
  M4.1b's measured 0.99 to 2.90 (plain, 189 slots). At 180 slots, 99.465% is close to
  M2.3's 99.38%.
- Extra miss stall per pass relative to C=1 at 189 slots: (misses per pass − C × 1.30) ×
  61 µs [ESTIMATE; an upper bound, because misses of different sessions to the same
  (layer, expert) in one pass coincide in a zero-copy read and are counted twice here]:

  | Case | Slots | Stall per pass | Per session (32K T0) |
  | --- | --- | --- | --- |
  | C=2 k=1 | 162 | 0.42 ms | 79.5 → 78.0, 85.6 → 83.9 |
  | C=4 k=0 | 162 | 1.51 ms | 41.2 to 44.9 |
  | C=4 k=0 | 140 | 2.73 ms | 39.2 to 42.6 |
  | C=4 k=0 | 130 | 3.46 ms | 38.1 to 41.3 |
  | C=4 k=1 | 162 | 1.51 ms | 41.8 to 54.7 |

- This is why memory tiering (§4.4) matters for C=4: it keeps slots near 160 rather than
  130.
- Interleaved real agent traffic (different code bases, the same harness) may share more
  experts than corpus chunks do. That is [OPEN]; M10.1 item 2 measures it.

### 2.9 Host loop

1. Build the pass plan:
   - choose the active sessions (scheduler, §3);
   - per session, its run of 1 + k_s tokens (the last accepted token plus drafts);
   - write `PTokSeq[N]`;
   - upload changed `PSessDesc` entries and page-table deltas;
   - this is small: at most 4 × 11 × 256 × 4 B = 45 KB when fully rewritten.
2. Embed and dequant per token (unchanged). The engram memcpy covers 16 rows per token
   (unchanged).
3. Launch `decode_window_ms<N>` (the multi-sequence code object; §6.1 for why it is
   separate).
4. D2H of the logits rows, then the batched sampler, then verify per session, then
   rollback per session.
5. Batched MTP for the next round.
6. Route report and the expert-cache refill policy (unchanged; it sees more tokens).

Per-pass host overhead grows with C only in steps 1 and 4. Both are O(C) small operations.
[OPEN: measure in M10.3 with the host profiler, target < 0.2 ms at C=4.]

---

## 3. Prefill scheduling

### 3.1 Constraints

- Prefill is a separate batched-GEMM path, `prefill()`.
  - Chunks are 4096 tokens.
  - Scratch of 904 MiB is lent from cache slots per call.
  - Cancel works between chunks.
  - The paired attention needs an even-position continuation.
- Decode passes and prefill chunks use the whole GPU, so they alternate. They never
  overlap.
- `retire()` is forbidden while slots are lent. A decoding session must therefore
  pre-grow its KV (`kv_ensure` with headroom for the next 1024 positions) before the
  scheduler lends slots to a prefill chunk.

### 3.2 Can prefill tokens and decode tokens share a pass? No (decision)

- Chunk time fit from M6.3 at 16K: t(c) = 69.3 ms + 0.2966 ms·c [DERIVED from the
  2048/4096 rates; ESTIMATE outside them]:

  | c | 512 | 1024 | 2048 | 4096 |
  | --- | --- | --- | --- | --- |
  | t(c) | 221 ms | 373 ms | 676.7 ms | 1,284.1 ms |

  The 4096 value reproduces 4096 / 1.2841 = 3,190 tok/s, M6.3's 3,189.8.
- A token added to a decode window costs at least T4 − T3 = 2.08 ms (4K) and up to
  T2 − T1 = 3.52 ms.
- Riding x prompt tokens in decode passes beats a separate chunk only if
  2.08·x < 69.3 + 0.2966·x, which means x < 38.9 tokens [DERIVED]. Even then it needs
  free room in the N budget, which N ≤ 4 rarely has.
- The workload's new-token counts are 60 to 8,000, all above the crossover. Mixing is
  rejected.
- A teacher-forced append of ≤ 32 tokens through the window could be reconsidered once
  N ≤ 8 exists; not planned.

### 3.3 Policy

Decode-first with a bounded prefill wait. SRPT among prefills. φ-share once the bound is
hit.

- **Decode-first.** A decode round of all active sessions takes 14 to 23 ms (§2.6), so
  delaying prefill by a round is cheap.
- **Bounded wait.** A prefill that has waited W_max (default 1.0 s, configurable) gets a
  φ share. The scheduler alternates one chunk of size c with decode rounds for
  t(c)·(1 − φ)/φ ms.
  - Default φ = 0.5 and c = 1024 while any session decodes, so decoders see at most a
    373 ms gap.
  - With no decoders active, c = 4096 at full speed.
- **SRPT among prefills.** The shortest remaining prompt goes first, with aging (wait time
  credit) to prevent starvation.
  - Small appends (60 to 2,000 tokens after an unpark) finish in one or two chunks and get
    the agent back to decoding.
  - A cold 58K prompt cannot block three agents' tool-result appends.
- **Effective prefill rate with decoders active.**
  - c = 1024 at φ = 0.5: 1024 / 0.373 = 2,745 tok/s raw.
  - About 1,373 tok/s over wall time, because the other 0.373 s per chunk goes to
    decode [DERIVED].
  - Decoders run at half rate while a prefill is in progress (φ = 0.5).

### 3.4 Latency each agent sees (example, [DERIVED] from the numbers above)

Agent A decodes 300 tokens while agent B returns with 7,000 new tokens on a 40K context.

| Scheme | B's time to first token | A's completion |
| --- | --- | --- |
| Today (single timeline): B must re-prefill 47K = 14.98 s at 3,138 tok/s | about 17.4 s (after A's turn) | unaffected |
| M10.2 (sessions, no batching): A finishes first, then unpark B (38 ms) and prefill 7K at chunk 4096 (2,215 ms) | about 4.6 s | 2.37 s |
| M10.4 policy: B waits W_max = 1.0 s while A decodes alone, then φ = 0.5 with c = 1024 until A ends, then c = 4096 | ≈ 4.8 s | ≈ 3.74 s |
| Pure processor sharing | 4.93 s | 3.74 s |

M10.4 row, [ESTIMATE]:
- A has 2.37 s of work. It decodes alone for 1.0 s, then gets half of the time for the
  remaining 1.37 s, so it ends at 1.0 + 2 × 1.37 = 3.74 s.
- Meanwhile B prefills for 1.37 s, about 3.67 chunks or 3,758 tokens. The remaining 3,242
  tokens take t(3,242) = 69.3 + 0.2966 × 3,242 = 1,031 ms at full speed. With the
  38 ms unpark, B's TTFT is ≈ 4.8 s.
- The policy keeps B within 1.04× of its M10.2 value and A within 1.58× of its solo
  time.
Without the bound, B would be starved behind a long decode. A 7,000-token prefill takes
2,215 ms at chunk 4096 and 2,561 ms at chunk 1024, so small chunks cost about 16% prefill
efficiency. That is the price of bounded decode gaps.

---

## 4. Memory and context capacity

### 4.1 Per-session footprint (int8 KV, the engine-wide format above 64K max context)

| Item | Bytes | Slot rows (66.7 MiB = 69.94 MB) |
| --- | --- | --- |
| KV per position, 11 layers | 14,872 B | 4,703 positions per row |
| KV, 58K session | 58,000 × 14,872 = 862.6 MB | 12.33 |
| KV, 32K session | 32,768 × 14,872 = 487.3 MB | 6.97 |
| GDN ring, R=3 (secondary, k ≤ 1) | 189.28 MiB | 2.84 |
| GDN ring, R=5 (primary, today) | 315.47 MiB | 4.73 |
| Prefix checkpoint (state + MTP hidden) | 63.1 MiB | (host, pageable) |
| Park image (KV + one recurrent snapshot), 58K | 862.6 + 66.16 = 928.7 MB | |

Park and unpark of a 58K session:
- 928.7 MB / 24.4 GB/s = 38.1 ms, or 32.7 ms at 28.4 GB/s [DERIVED; H2D measured, D2H not
  measured, M10.1].
- NVMe at 3.49 GB/s: 266 ms [DERIVED].

F16 KV doubles the per-position cost: 26,048 B, so 2,685 positions per row. Concurrency at
58K × C therefore needs int8. The server should open with a max context above 65,536 when
concurrency is on.

### 4.2 Paged pool and the primary prefix

- **Primary session.** It keeps today's contiguous per-layer KV (M7.4c static aliasing on
  the top expert-slot rows, grown by `kv_ensure`) and the R = 5 ring. The unchanged C=1
  kernels run on it, and the multi-sequence kernel addresses it with `paged = 0`.
- **Secondary sessions.**
  - Their pages are (layer, 1024 positions) pieces of 1,384,448 B: K 524,288 + V 524,288
    + idxraw 262,144 + pooled 65,536 + Ks 4,096 + Vs 4,096.
  - Every sub-array is 4 KiB aligned, and each of K, idxraw, pooled and the scales divides
    2 MiB.
  - The pieces are carved from whole expert-slot rows, taken from and returned to the
    cache like today's KV growth: 69.94 MB / 1.384 MB = 50 pieces per row. Runtime VMM
    map/unmap stays forbidden, so this is static aliasing only.
- **Promotion.**
  - When the primary goes idle and a secondary is the only active session, the scheduler
    promotes it: its pages are copied into the contiguous layout.
  - 862.6 MB read + written is 1.725 GB of traffic; at 616 GB/s that is ≥ 2.8 ms
    [DERIVED lower bound; estimate 3 to 6 ms].
  - The solo agent is then back on the C=1 kernels.
- **Exactness.** Pages are copies of the same bytes, so promotion and demotion do not
  change results.

### 4.3 Budgets (slots per layer left for experts) [DERIVED, from 189 at 4K and the footprints above]

| Scenario | KV rows | Ring rows | Slots left | Sim hit % (§2.8) |
| --- | --- | --- | --- | --- |
| C=1, 32K | 6.10 | 0 | 182.9 (M7.2 measured 181 to 182) | 99.4 to 99.5 |
| C=1, 128K | 27.00 | 0 | 162.0 (M7.2: 161 to 162) | 99.1 |
| C=2, 2 × 58K, both resident | 23.80 | 2.84 | 162.4 | 98.5 (C=2) |
| C=4, 4 × 32K = the M10 exit target of 128K total | 27.00 | 8.51 | 153.5 | between 97.6 (161) and 96.1 (140) at C=4 |
| C=4, 4 × 58K, all resident | 48.46 | 8.51 | 132.0 | ≈ 95.2 (130) |
| C=4, 4 × 58K, idxraw host-only (§4.4a) | 39.29 | 8.51 | 141.2 | ≈ 96.1 (140) |
| C=4, 4 × 58K, secondaries block-tiered (§4.4b) | 12.33 + 3 × 1.91 | 8.51 | 163.3 | ≈ 97.7 (162) |

**Expert cache vs KV trade.**
- One slot row is one expert per layer, and is worth 4,703 positions of int8 KV.
- From the sim table, C=4 loses (97.656 − 96.101) / 22 = 0.071 percentage points of hit
  rate per slot between 162 and 140 slots. That is (49.91 − 30.00) / 22 = 0.905 extra
  misses per pass per row, × 61 µs = 0.055 ms of stall per pass per row [ESTIMATE].
- Row by row, giving KV to experts is worth it only if those positions would otherwise
  live on the host at a higher cost.
- Policy: always keep active sessions resident. Park idle sessions. Use tiering (§4.4)
  only for the beyond-58K tail, and for C=4 when slots would fall below about 150.

### 4.4 The inventive part: making context cheap in VRAM

**(a) idxraw host-only.**
- The 256 B per position per layer of raw indexer keys (idxraw) is used to build pooled
  keys. Pooled keys are 1 per 4 positions, 64 B per position per layer.
- If idxraw is never re-read by decode after pooling, it can be written through to pinned
  host and dropped from VRAM. That saves 2,816 B per position, 19% of the int8 KV:
  14,872 → 12,056 B, 5,801 positions per row.
- [OPEN: confirm in the kernel source that decode reads idxraw only for the open
  (not yet pooled) 4-position group. If so, keep that tail in VRAM.] Exact.

**(b) Sparse-attention KV block cache.**
- QSA attends only to the top-k selected 4-position blocks per token per layer. Top-k is
  512 blocks, i.e. 2,048 positions, per the M6.2 selstat normalisation.
- Keep resident:
  - the pooled keys of the whole context (needed for scoring);
  - the most recent window;
  - a VRAM cache of K/V blocks, managed like the expert cache with LFU decay.
- Misses read the block's 4,128 B (4 × 1,032 B: K 512 + V 512 + 2 scales × 4 per position)
  zero-copy from the pinned host copy, which is always complete (write-through). Exact:
  same bytes, same order of accumulation.
- Per 58K session:
  - pooled 58,000 × 64 × 11 = 40.8 MB;
  - cache 2,048 blocks × 4,128 B × 11 = 93.0 MB;
  - total 133.8 MB = 1.91 rows instead of 12.33 [DERIVED].
- Selection churn (measured, M6.2 selstat, prefill at depth 12 to 14K, F16): the median
  union of selected blocks over G consecutive tokens, divided by 512:

  | pos0 | G=4 | G=8 | G=16 | G=32 |
  | --- | --- | --- | --- | --- |
  | 12288 | 1.584 | 1.960 | 2.433 | 2.991 |
  | 14336 | 1.605 | 1.993 | 2.444 | 2.971 |

  - Marginal new blocks per token per layer: 48.1 (G 4→8), 30.3 (8→16), 17.9 (16→32)
    [DERIVED: (1.960 − 1.584) × 512 / 4 = 48.1, and so on].
  - A 2,048-block cache holds more than the G=32 union (2.991 × 512 = 1,531). Its steady
    miss rate is therefore at most about 17.9 blocks per token per layer, i.e. about 179
    per token over 10 layers = 739 KB per token [ESTIMATE].
  - At 24.4 GB/s that is 30.3 µs per token, if small transfers were efficient. They are
    not known to be: a 4 KiB copy took 10.1 µs (0.41 GB/s) [MEASURED].
  - Zero-copy reads from inside the attention kernel avoid copy launch costs, but their
    small-read efficiency is [OPEN]. M10.1 item 4 measures it.
  - The selstat data is prefill at 12 to 14K. Decode at 32 to 58K may churn differently:
    [OPEN], M10.1 item 4.
- Use: only for secondaries at C=4 and for single-session contexts beyond what fits. The
  block cache is gated on the churn measurement (M10.7).

**(c) Cross-session prefix page sharing.**
- Agents from the same harness share the system prompt and tool definitions. The pi
  system prompt request was 1,532 tokens (M9.2 [MEASURED]).
- Sub-agents forked from a parent conversation share far more.
- Page sharing:
  - KV pages of a common prefix are immutable once full.
  - Refcounted pages can be mapped into several sessions' page tables.
- The recurrent state cannot be shared page-wise. A fork needs a GDN checkpoint at a page
  boundary (63.1 MiB, the existing checkpoint format). The fork re-prefills the
  remainder, which is less than 1,024 tokens: under 373 ms at chunk 1024, less for fewer
  tokens.
- Page boundaries at multiples of 1024 are even, which satisfies the paired-attention
  continuation.
- Benefit: proportional to shared length. For a forked sub-agent at 30K it saves
  30,000 × 14,872 = 446 MB of VRAM and a 9.56 s prefill [DERIVED].

**(d) Eviction tiers.**
- The order is VRAM (active) → pinned host (parked, budget) → NVMe (O_DIRECT, in a
  nodatacow directory) → drop, recomputable from the prefix checkpoints or by re-prefill.
- Host RAM: 30.4 GiB visible (32.6 GB) − 22.7 GB engine peak leaves about 9.9 GB for the
  OS, other agents' tools and parked state [DERIVED].
- Proposed pinned budget for parked sessions: 4 GiB. That is 4 × 2^30 / 928.7 MB = 4.6
  parked 58K sessions. Beyond that, sessions spill to NVMe (266 ms to restore a 58K
  session at QD1 sequential).
- Host memory pressure has caused barrier timeouts before (M7.10). The pinned budget must
  be fixed at startup (pinned once, like the expert store) and never grown under
  pressure.

### 4.5 Unknowns and the measurements that settle them (all in M10.1)

1. Cost of N = 5..8 passes (token-group variant prototype, `phase_bench`) and of
   `kv_addr` paging.
2. Cross-session expert union and miss rate on real interleaved agent traffic (replay of
   journal prompts, routing dump).
3. Acceptance at T=1.0, top_k 20, top_p 0.95 per session (M5.5 has T0 and T0.7 only).
4. QSA block-selection churn during decode at 32K and 58K, and the small zero-copy read
   efficiency.
5. D2H bandwidth for parking. Today only H2D is measured.
6. Chunk fixed cost at 32 to 58K depth. The 69.3 ms fit is from 16K.

---

## 5. Server

### 5.1 Session table and request routing

- The OpenAI-compatible API has no session id. Requests map to sessions by **longest
  prefix match** on token ids:
  - The server keeps, per session, a rolling hash per 1024-token page of its history.
  - A request's prompt is tokenised and hashed the same way. The session with the
    longest matching page chain wins, and is then verified token by token from the last
    page.
  - An optional header `X-Maavo-Session` overrides the match.
- Outcomes:
  - **The prompt extends a session's history** (normal agent turn): unpark if needed, then
    prefill only the new tokens.
  - **Partial match** (the agent edited or compacted history): restore that session from
    its latest checkpoint at or below the LCP, then prefill the rest.
  - **Match against a shared prefix** (system prompt, fork): create a new session that
    maps the shared pages (§4.4c).
  - **No match:** new session; evict the LRU parked session if the table is full.
- Ties go to the most recently used session. Matching happens on the host and takes
  about 1 ms for 58K tokens [ESTIMATE].

### 5.2 Queueing, admission, fairness

- At most C_max active sessions (default 4, configurable 1..4). Further requests queue,
  FIFO with an aging credit.
- Decode fairness is structural: every active session gets one round per pass. Prefill
  follows §3.3.
- Per-session token budgets come from the request's `max_tokens`. The server does not
  pre-empt a decoding session in favour of another decoder.

### 5.3 Cancellation

- Client disconnect or an explicit cancel marks the session as cancelled.
- In decode, the next pass plan simply omits its tokens. Its state rolls back to the last
  accepted token, and the session is kept for the next turn.
- In prefill, cancel takes effect between chunks (existing). The session keeps the prefix
  up to the last finished chunk, plus a checkpoint if one falls there.
- No pass is aborted mid-flight, because the other sessions' tokens are in it.

### 5.4 Observability

Per session:
- queue wait;
- TTFT split into match, unpark, prefill, first pass;
- prefill tok/s;
- decode tok/s;
- k and acceptance.

Per pass:
- N;
- the sessions in it;
- union size;
- misses;
- pass ms.

Pool state:
- pages per tier;
- parked sessions;
- pinned bytes used;
- NVMe spills;
- promotions.

These are exported on the existing metrics endpoint and in the journal line per request.
M9.3 is adding timing fields to `engine_backend.cpp`, and this extends them.

---

## 6. C=1 protection

1. **Flag off (`concurrency = 0`, the default until M10.8 passes).**
   - The multi-sequence kernel is a separate code object, `decode_window_ms*`.
   - The C=1 `decode_window_n*` / `ns*` objects must be byte-identical to the previous
     build. The test compares ISA dumps (`--save-temps` disassembly) in ctest.
   - The server's session table is built but holds one session; switching is the only
     new path.
2. **Flag on, one active session.**
   - The session is the primary (promoted if needed, §4.2) and runs the unchanged C=1
     kernels and the existing controller.
   - Acceptance: paired, interleaved A/B of C=1 decode and prefill, flag off vs flag on
     with one client, within noise (one lock hold, the plan's measurement rules).
3. **Idle sessions do not tax the active one.**
   - A session idle for T_idle (default 2 s after its turn ends) is parked.
   - Its pages and ring rows return to the expert cache, so a solo agent's slots return
     to the C=1 count (189 at 4K).
4. **Batching only when it wins.**
   - At C ≥ 2 the joint controller compares batched rounds against serving sessions one
     after another, using its measured T(N) table.
   - The model says batched always wins at C ≥ 2 (§2.6, ratios ≥ 1.06). The check guards
     against model error.

---

## 7. Staged implementation plan

Each stage is a separate task and a separate commit. A stage passes only
when all its acceptance tests pass.

**M10.1: measurements and replay harness.** GPU, sessions with the server
stopped.
- Build a replay harness from the server journal. `scripts/bench/agent_replay*.{py,sh}`
  exist as a start. It replays two to four agents' request sequences with their real
  prompt reuse and timing gaps.
- Measurements (§4.5):
  - (1) a phase_bench prototype of N=5..8 by token groups, and the paged `kv_addr`
    overhead;
  - (2) a routing dump of interleaved real prompts, then the cache sim on real traffic;
  - (3) acceptance at T=1.0 / top_k 20 / top_p 0.95;
  - (4) decode block-selection churn at 32K and 58K, and the zero-copy 4 KB-block read
    rate;
  - (5) D2H pinned bandwidth for 0.9 GB;
  - (6) prefill chunk fit at 32K and 58K.
- Acceptance: every number in §2.6 and §4.3 re-derived from measurements and the model
  updated; the replay harness reproduces the journal's prompt sizes.

**M10.2: sessions, park and unpark, prefix routing** (no kernel change; the largest
practical win).
- Session table with multiple histories. The prefix-checkpoint store is keyed by session.
- `save_state` / `load_state` extended to pinned-host park slots, under a fixed pinned
  budget.
- Request routing (§5.1), request-granular scheduling (one generation at a time remains),
  cancellation, metrics.
- Acceptance:
  - **(a)** A park, then unpark, then continue sequence is bit-identical to running
    without the park (greedy; deterministic sampling with a fixed seed).
  - **(b)** Two-agent replay: the second agent's TTFT after a switch is unpark plus new
    tokens only (no re-prefill). Unpark is ≤ 50 ms for 58K.
  - **(c)** C=1 replay unchanged (paired A/B).

**M10.3: multi-sequence window kernel, N ≤ 4.**
- `PTokSeq` and `PSessDesc`, `kv_addr` with primary and paged sessions, per-session GDN
  rings (R = k_max + 2 for secondaries), batched MTP, batched sampler, per-session
  rollback.
- Acceptance:
  - **(a)** Bit-exactness: for C=2..4 sessions at different depths (4K, 32K, mixed), every
    token's logits and outputs equal the per-session window runs (`maavo_gpu_tests
    window_ms` filter).
  - **(b)** ISA identity of the C=1 objects.
  - **(c)** Measured pass ms for C=2 k=1 and C=4 k=0 within the §2.6 bands, or the model
    is updated.

**M10.4: scheduler.**
- Continuous batching: sessions join and leave between passes.
- Chunked-prefill interleave with the bounded wait, SRPT, φ share and chunk-size switch.
- Pre-growth before lending.
- Joint draft controller.
- Primary promotion and idle parking.
- Acceptance:
  - two- and four-agent replay: aggregate tok/s ≥ 1.2× the M10.2 time-sliced aggregate at
    C=2, with no agent's TTFT more than 1.5× its M10.2 value;
  - C=1 unchanged.

**M10.5: N ≤ 8 token groups, and a WMMA study.**
- Only if M10.1 (1) shows a C=4, N=8 round (pass plus batched draft) below 37.1 ms at
  32K. That is the break-even with k=0's best of 48.2 tok/s per session:
  1.7895 / 48.2 = 37.1 ms [DERIVED].
- Acceptance: C=4 k=1 measurably faster than C=4 k=0 on the replay.

**M10.6: memory extensions.**
- idxraw host-only, if confirmed.
- Prefix page sharing with refcounts.
- NVMe tier for parked sessions.
- Acceptance:
  - exactness;
  - 4 × 58K sessions held, with at least 140 slots per layer at C=4 active;
  - parked-session restore from NVMe ≤ 300 ms for 58K.

**M10.7: sparse-attention KV block cache.**
- Gated on M10.1 (4) showing steady misses ≤ 20 blocks per token per layer and an
  efficient zero-copy rate.
- Acceptance: exactness, and C=4 × 58K at ≥ 160 slots.

**M10.8: production replay acceptance.**
- The M10 exit criterion: C=4 on a shared pool at 128K total; C=1 unchanged with the flag
  off.
- Report per-agent and aggregate tok/s and TTFTs against M10.2.

---

## 8. Risks (riskiest first)

1. **The cost of N > 4 passes.**
   - The token-group loop re-issues weights, and spills may grow.
   - If d is near T2 − T1 (3.5 ms), k ≥ 1 at C ≥ 3 never pays, and C=4 stays at k=0:
     43.9 to 48.2 per agent.
   - Mitigation: N ≤ 4 delivers the C=2 k=1 and C=4 k=0 numbers on its own.
2. **Cross-session expert union and misses on real traffic.**
   - Corpus chunks are not real agents. Real agents could share more (the same code base)
     or less (different languages).
   - The C=4 stall band is 1.5 to 3.5 ms per pass.
3. **Acceptance at T=1.0.** Unmeasured; it could be well below T0.7. This lowers the C=1
   reference and the batched numbers alike. The ratios are less sensitive.
4. **Paged addressing overhead.** One table lookup per block range in Q3 to Q5. If it is
   costly at depth, the primary-prefix layout limits the damage to secondaries.
5. **Host RAM pressure.** About 9.9 GB of headroom must hold OS, tools, checkpoints and the
   4 GiB parked budget. Barrier timeouts under pressure (M7.10) are the failure mode.
6. **Prefill chunk fixed cost at depth.** If the 69.3 ms intercept grows at 58K, chunk
   1024 under decoders loses more than 16%.
7. **Selection churn at 32 to 58K decode.** It decides whether the block cache (M10.7) is
   worth building. M10.2 to M10.6 do not depend on it.
8. **The lend and retire interaction.** A decoding session that needs to grow during a
   lent prefill would stall. Mitigation: pre-growth with 1024-position headroom (§3.1).

---

## Appendix A: derivations

- Snapshot: 30 GDN layers × (32 heads × 128 × 128 × 4 B = 2,097,152 + conv 8192 × 3 × 4 =
  98,304) + PLE history 9 × 8192 × 4 = 294,912 (`ple_hist`, also per ring slot; `save_state`) =
  66,158,592 B. Ring R: R × that.
- KV per position per layer, int8: 512 + 512 + 4 + 4 + 256 + 64 = 1,352. With 11 layers:
  14,872. Without idxraw: 11 × 1,096 = 12,056. F16: 11 × (1,024 + 1,024 + 256 + 64) =
  26,048.
- 128K × 11 layers: int8 1.949 GB, F16 3.414 GB. The plan's 1.68 / 3.355 GB figures come
  from a different layer and field count. The code formula is used here.
- Slots left = 189 − (P_total − 4,096) × 14,872 / 69,940,019 − s × R × 66,158,592 /
  69,940,019. Reproduces M7.2: P = 32,768 gives 182.9 (measured 181 to 182); P = 131,072
  gives 162.0 (measured 161 to 162).
- Park: (58,000 × 14,872 + 66,158,592) B = 928.7 MB; / 24.4 GB/s = 38.1 ms; / 28.4 GB/s =
  32.7 ms; / 3.49 GB/s = 266 ms.
- Miss cost: 1.704 MB per (layer, expert) / 28 GB/s = 60.9 µs.

## Appendix B: models (scratchpad scripts, reproducible from these formulas)

### B.1 Throughput model (`model.py`, `model_flat.py`)

- T(N) = M7.8 pass ms, for N ≤ 4.
- N > 4: T(4) + (N − 4)·d, with d ∈ {T4 − T3, T2 − T1}.
- ΔU = U_cross(C, w = k + 1) − U_single(N = C·w), from the M2.3 routing corpus with 500
  random trials (seed 7).
- Round = T(N) + m·ΔU + draft. m ∈ {0.110, 0.320} ms. Draft ∈ {DRAFT[k],
  C × DRAFT[k]}.
- Per session = E(k) / round. Time-slicing per session = max_k E(k) / (T(k + 1) +
  DRAFT[k]) / C.
- `model_flat.py`: T(N) = T(1) + 0.5·(T_meas(N) − T(1)).

### B.2 Cache simulation (`cachesim.py`)

- One cache per layer with S slots.
- Per token: all scores decay by 2^(−1/125), the 8 selected experts get +1, and a missed
  expert replaces the lowest-score resident not selected by that token.
- 2,048 warm-up tokens per stream. Layers 0, 4, ..., 36.
- C streams interleave token by token: C=2 pairs (0,5), (1,6), ...; C=4 (0,3,6,9) and
  (1,4,7,2).
- Misses per token = (1 − hit) × 8 × 40.

### B.3 Selection churn

From `bench/results/m6.2/prefill_speed_iq4xs_cache_selstat.log` (`MAAVO_PF_SELSTAT`,
`src/models/qwen4/engine/prefill.cpp`). Medians as printed; marginal blocks per token =
Δ(ratio) × 512 / ΔG.
