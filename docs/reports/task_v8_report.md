# Task V8: audit of the decode path for overlooked levers

2026-12-23, base 504d1bf. CPU and reading only: no GPU run, no product code changed. **Every gain below is an estimate.** Only the inputs are measured.

## 1. Result

- **Best new find: the MTP catch-up steps compute 12 of 19 phases whose output nobody reads.** Skipping them changes no draft. Estimate: 0.17 to 0.22 ms per round headless, 0.21 to 0.30 monitors.
- **The largest dense gap is `ssm_out` and `qsa o` at N=3 and N=4.** At N=3 they take 785 and 256 us longer per pass than at N=2, for the same weight bytes. N=3 is slower than N=4, and slower than it was before M7.17 to M7.20.
- **In monitors mode every draft call starts with about 0.43 ms that headless does not have.** It does not grow with the number of drafts, but it does grow with the missed experts. The likely cause is the refill copies; that is not proven.
- **M7.18 decided on a wrong fact:** production does launch cooperatively (`scripts/serve.sh`, `--coop`). It is worth only about 0.05 ms per round.
- The gains do not add up freely: several change the same kernel, and code generation alone has moved this kernel by 0.1 to 0.9 ms (M7.21a).

Raw-file prefix: `R/` = `bench/results/`.

## 2. Ranked table

ms per round; h = headless, m = monitors. "Upper" means the whole gap closes, which is unlikely.

| # | Lever | Evidence | Est. h | Est. m | Cheapest disproof | Risk |
|--:|---|---|--:|--:|---|---|
| 1 | MTP catch-up steps: stop after Q2 | code + measured cost per step | 0.17-0.22 | 0.21-0.30 | compile switch in `decode_mtp.hip`, replay, compare drafts | low: buffer parity, route log |
| 2 | `ssm_out` + `qsa o` at N=3/4 as fast as at N=2 | measured phases | 0.27 upper | 0.36 upper | N=4 template for these two phases inside n3 | medium: code generation. **V6 owns it** |
| 3 | 56 or 60 workgroups with monitors | 40 to 52 measured, 60 never | 0 | 0.58-0.79 (model, 60) | `run.py` pairs of M7.21a item 5 | desktop stutter; **requires approval** |
| 4 | No refill copy starts while a draft runs | two fits + `pi_refill_after_loan` | about 0 | 0.43 upper | env gate in the policy thread, replay | refills finish later |
| 5 | Hide the host engram gather | measured per round | 0.19 upper | 0.22 upper | `--engram-prestage` A/B, no code | low as an A/B; medium if the window launches first |
| 6 | Block verification instead of per-token | paper; not simulated here | 0.12 | 0.27 | CPU replay with dumped p and q rows | changes the sampled path; exactness must be proven |
| 7 | Compact top-k for N>=2 only | M7.7 pass times, old object | 0.12 | 0.26 | rebuild one `.co`, `ab.py` at 32K | may be code-generation luck; bit identity never checked |
| 8 | N-gram drafts when the match is >= 8 tokens | 3,369 reply tokens, CPU | 0.1-0.2, low confidence | 0.1-0.2, low confidence | same count against real MTP hits per position | the MTP may already hit there |
| 9 | Sampler: work on the top-k survivors only | code | about 0.07 | about 0.07 | sampler microbenchmark | low |
| 10 | Drop `--coop` | M7.18 microbenchmarks | 0.04 | 0.05 | remove one flag | co-residency hang; see 3.8 |

## 3. Details

### 3.1 MTP catch-up (new)

`decode_mtp.hip` runs `ncatch + nd - 1` steps per call. Without a head a step runs 19 phases. For a step before the last catch-up token:
- its successor takes the **trunk's** hidden state (`tk.hsrc[step]`), not this step's residual;
- block 40 is the only MTP layer;
- so only its K, V and indexer rows are used later. Those are done after 7 phases: M_EMB, M_EH, A0A, A1A, A2A, Q1, Q2.

Scores, top-k, attention, the ffn mixer and the whole MoE are discarded. Prefill already fills this cache without them (`prefill.cpp`, `mtp_fill`). M5.2 introduced the loop and noted 0.2 to 0.3 ms per extra token; no report says the work is unused.

**Cost, measured** (fit over rounds >= 4 of `R/vp26/base1/*.server.log`; h1 and m1, the repeats agree within 0.011 ms on every coefficient):

| | constant | per draft | per extra catch-up token | mean extra tokens per round |
|---|--:|--:|--:|--:|
| headless | -0.009 | 0.713 | 0.323 | 0.998 |
| monitors | 0.423 | 0.702 | 0.349 | 1.214 |

**Estimate.** The 7 needed phases take about 103 us (M5.2 profile, short context).
- Upper end: (0.323 - 0.103) x 0.998 = 0.22 h; (0.349 - 0.103) x 1.214 = 0.30 m.
- Lower end, if only 0.17 ms per step goes away: 0.17 h, 0.21 m.
- Real monitors requests accept 1.34 per round (median of 53 in the dashboard database), so 0.23 to 0.33.
- The needed phases could also run as one batch over all catch-up tokens. Not estimated.

**Pitfalls**
- A full step flips the residual buffer twice, a cut step once. The chained launches read buffer 1 (`engine.cpp`, `mtp_draft_sampled`), so reset `cur` at each step.
- Skipped steps write no route log. The host must not report those 8 ids to the cache policy.
- V2 edits the same kernel and launch code.

### 3.2 Phases against 616 GB/s

Measured: `R/m7.21c/phase_160.log` (4K, int8 KV, 60 WGs, 160 slots). Floor = bytes / 616 GB/s; expert unions 12.9 / 16.9 / 20.3 from M3.6. Script and output: `R/vp26/v8/gap.py`, `gap.txt`. All in us per pass.

| Phase | Floor N=2/3/4 | Measured N=2/3/4 | Gap N=2/3/4 |
|---|---|---|---|
| gdn qkvz | 849 | 1620 / 1972 / 2234 | 771 / 1122 / 1384 |
| moe down | 566 / 720 / 850 | 1464 / 1871 / 2089 | 898 / 1152 / 1239 |
| moe gate/up | 933 / 1223 / 1469 | 1674 / 2119 / 2444 | 741 / 896 / 975 |
| gdn step | 204 | 619 / 845 / 990 | 415 / 641 / 786 |
| **gdn ssm_out** | 434 | 758 / **1543** / 1216 | 324 / **1109** / 782 |
| hc up, both | 224 | 1172 / 1473 / 1571 | 949 / 1250 / 1347 |
| hc down, both | 294 | 1047 / 1500 / 1535 | 754 / 1206 / 1241 |
| shared gate/up | 145 | 448 / 552 / 590 | 304 / 407 / 445 |
| head | 677 | 747 / 839 / 1120 | 69 / 162 / 443 |
| router | 136 | 373 / 404 / 507 | 237 / 268 / 371 |
| qsa q/k/v/idx | 368 | 578 / 709 / 734 | 210 / 341 / 366 |
| **qsa o** | 145 | 269 / **525** / 419 | 124 / **380** / 274 |

Most gaps have an explanation in M7.8, M7.12 or M7.14 (barriers, cold start, latency-bound loops). Two do not:

1. **`ssm_out` and `qsa o` at N=3.** M7.14 saw the jump and did not find the cause. It has since grown: 1222 / 415 us in M7.8, 1550 / 528 in `R/m7.21c/phase_119.log`. No report mentions the growth. The whole-pass gains of M7.17 to M7.20 are real, so other phases gained more.
   - Excess over N=2: 785 + 256 = 1041 us at N=3, 458 + 150 = 608 at N=4.
   - With the replay's shares (h: N=3 15.6 %, N=4 18.2 %; m: 10.9 %, 40.9 %): 0.27 ms h, 0.36 m. This assumes N=2 speed at every N.
   - Cheap partial fix: the tile code clamps `n < ntok`, so N=3 could run these two phases with the N=4 template. That is worth 327 + 106 = 433 us per N=3 pass, or 0.07 h and 0.05 m.
2. **The head at N=4:** 1120 us against 839 at N=3, same weights. Probably compute-bound; not checked.

### 3.3 Workgroups with monitors

52 was chosen against 40 only (plan, 2026-12-21). M7.21a item 5 proposed 56 and 60; I found no result.
- Model: time per token = a + b / WGs, fitted to the two measured points.
- Short greedy 104.23 to 113.75 tok/s gives 0.357 ms per token from 52 to 60; the 23,815-token case (102.65 to 109.21) gives 0.260.
- Times 2.217 tokens per round: 0.58 to 0.79 ms.
- Two points cannot test the model. The draft gives no support for it: its cost per draft is the same at 52 and 60 (3.1).

### 3.4 Draft start in monitors mode

- The constant in 3.1 is 0.42 to 0.43 ms higher in monitors mode, while the slopes are equal. So it is paid once per call.
- Dashboard requests agree: 0.0039 ms of draft time per missed selection (n = 48, monitors, streamed). At the median of 91.7 misses that is 0.36 ms.
- Refills may start once the pass that could still use the slot has ended (`expert_cache.cpp`, `EpochWait`), so they start right when the next draft does.
- `pi_refill_after_loan.md`: the first draft took 5.5 to 25.5 ms with refills running and 1.7 to 2.3 with them finished.
- That report rejected holding refills for many passes. Holding them only during a draft (about 2.3 of 22.3 ms) was not tried.
- **For V2 and V3.** Not proven: 52 against 60 workgroups differs in the same comparison.

### 3.5 Host engram gather

- Measured: 0.193 ms per round h, 0.223 m, with 21 and 24 minor page faults. The GPU idles meanwhile.
- M9.4 measured about 14 us when the pages were already mapped, and 150 when not.
- M9.3 rejected the prestage helper with a cold table and a load near 4. Decode has about no major faults today, so that verdict is stale. The helper covers only the first token of the window.
- CPU probe, 48 random cached rows, load 3.6 to 4.9, `R/vp26/v8/gather_cpu.log`, three runs: engine path 85.6 / 97.6 / 116.8 us, `pread` 49.4 / 49.7 / 47.8, already mapped 38.7 / 31.5 / 31.2. Runs 2 and 3 had major faults, so treat them as rough.
- `--engram-read pread` exists, but M9.3 showed that its pages leave the page cache first.
- Full version: launch the window first and gather while block 0 runs (the rows are needed in block 1). It needs a flag the kernel waits on.

### 3.6 QSA top-k

- One workgroup per token works; the others idle. At 32K: 291 / 309 / 331 / 329 us per pass for N=1..4 (`R/m7.7/attr2_f16_build_m77_ref.log`).
- M7.7 rejected its compact version because N=1 got slower. N=1 now has its own code object.
- M7.7 pass times: N=2 equal, N=3 -0.1, N=4 -0.6 ms. With the replay's shares: 0.12 h, 0.26 m.
- **Caution:** at N=4, `ssm_out`, `qkvz` and `qsa o` fell by 135, 152 and 47 us in the same build. Much of the 0.6 ms is therefore code generation, not top-k.

### 3.7 Sampler

After top-k, about 20 candidates are left. The kernel still sweeps the full row four times for top-p, once for the sum and once for the residual. A candidate list removes those sweeps.
- Verify at k=2 is about 101 us (M9.9 minus M9.16).
- Estimate: 6 sweeps x about 7 us = 0.04 ms per verify, plus about 0.015 per draft: 0.07 ms per round.

### 3.8 Launch mode

- `scripts/serve.sh`, `agent_replay_ab.sh` and `maavo-long` all launch cooperatively, so benchmarks and production agree.
- A sampled round has 2k + 2 launches. With M7.18's 9.6 us per boundary and 7.0 per launch after a wait: 41 us h (k = 1.52), 48 m (k = 1.93).
- Before dropping `--coop`: the policy thread's copies run beside the grid, and M7.18 asks for its faulty co-residency test to be fixed first.

### 3.9 Published work that keeps the output distribution

| Paper | Reports | Here |
|---|---|---|
| [Block Verification](https://arxiv.org/abs/2403.10444) (Sun et al., ICLR 2025) | At 4 drafts +3.36 % and +3.16 % tokens per pass with two drafters (tables 6 and 8). Equal to token verification at 1 draft | Only the accept step changes. I assume +1.1 % at k=2 and +2.2 % at k=3, linear from 0 at k=1. By time per token that is 0.12 ms h, 0.27 m |
| [SuffixDecoding](https://arxiv.org/abs/2411.04975) | 2.5x mean over plain decoding on SWE-Bench ([authors' blog](https://www.cs.cmu.edu/~csd-phd-blog/2025/suffix-decoding/)) | Our baseline already has an MTP and at most 3 drafts, so far less is left. Own count below |
| [SpecDec++](https://arxiv.org/abs/2405.19715) | About 7 to 11 % over a fixed length, by predicting acceptance | V1's topic |
| [Recursive Speculative Decoding](https://arxiv.org/abs/2402.14160) | Draft trees without replacement | The recurrent GDN state would need a copy per branch. Not proposed |

I read the block verification tables; the other three are from abstracts and search summaries.

**N-gram count** (`R/vp26/v8/ngram.py`, `ngram.log`; 3,369 reply tokens of two replays, context rebuilt approximately). With a match of 8 or more tokens (9.1 % of positions) the next token is right in 82.7 % of cases, and 2.11 of 3 drafts are accepted. The MTP averages about 1.70 of 3 in k=3 rounds. I could not compare both on the same positions, and the MTP may be better than its average there.

## 4. Settings and early decisions

| Item | Set by | What changed since | Verdict |
|---|---|---|---|
| Draft priors 0.85 / 0.75 / 0.65 | M5.5, greedy chat | T=1 agent text: first draft 0.753 h, 0.787 m at k=1 | stale, **V1** |
| Cost table: verify 14.045 / 17.556 / 19.910 ms, draft 0.900 / 1.633 / 2.174 | M9.5b, headless | medians now: h 13.19 / 17.20 / 19.32 and 0.96 / 1.81 / 2.74; m 15.68 / 19.79 / 21.90 and 1.24 / 2.08 / 3.14 | stale, and one table for both modes, **V1** |
| At most 3 drafts | M5.1, old MTP weights | all three accepted in 42 to 44 % of k=3 rounds | keep: a 4th gives about 0.42 x 0.7 x 10.1 = 3.0 ms (0.7 assumed) and costs about 3.1 |
| Half-life 125, seed profile | M2.3, 40,960 tokens, F32, 180 slots | 119 slots; rejected drafts also count as tokens | **V3** |
| Statistics of the MTP layer | M5.2 | no seed profile, slots fill on demand; the server reports trunk misses only | **V3**: misses of block 40 are invisible |
| int8 KV above 64K context | M7.2, for memory | agents use 20K to 40K | keep: at 32K N=2 took 14.26-14.31 ms, F16 14.47-14.66 (`R/m7.7/final_depth_*.log`, runs 2 and 3) |
| Q4_K file for the MTP | M5.4, the kernel lacked Q8_0 | a Q8_0 kernel exists (M12.1) | untested; no other quantization is on disk |
| Image kernels | M11.3b | used only by sessions with images | text unaffected; speed with images not checked |
| Logits of all rows and full vocabulary | M5.3 | top-k 20 | about 1.7 us per row to write; not worth work |
| Hidden state, positions, rollback, restore | M5.1, M9.5b | - | read, no fault found |

**First rounds.** In the replay, round 0 costs 33 to 36 ms more verify and 5.3 to 5.5 ms more draft than a later one. The excess of rounds 0 to 3, spread over all rounds, is 0.35 ms h and 0.80 m. Real replies are longer, so their share is smaller. Two fixes were rejected today (`pi_refill_after_loan.md`).

**Benchmarks differ from production.** For V4, V5 and V6: `ab.py` defaults to `--ctx 40000`, which selects **F16** KV, and to a depth of 4K. Use `--ctx 131344 --lens 32768`. `maavo-long` always runs 60 workgroups.

## 5. Claims the raw data does not support

1. **M7.18 and plan line 1201:** "used by maavo-server ... is the plain launch". `serve.sh` passes `--coop`. The decision that production does not pay the cost is wrong. M7.19 repeats it ("the server's non-cooperative launch mode").
2. **M7.7:** "auto and `--kv-int8 0` both ran the F16 layout". `final_depth_kvauto.log` says `KV cache int8 (auto: max_ctx 131344 > 65536)`. Its final table is therefore an int8 against F16 comparison.
3. **M7.7:** the -0.6 ms at N=4 is presented with the top-k change, but the phases show a large part elsewhere (3.6).
4. **M9.3:** "gives nothing" for the prestage was measured at a load the project discards, with a cold table.

## 6. Rejected

- A 4th draft: breaks even (section 4).
- Lossless head screening for top-20: M7.15 estimates 67 us at N=3 for a new weight layout.
- F32 routers as BF16: M7.15 estimates about 66 us per token at N=1. Low priority; not bit-exact without its second step.
- Draft trees: recurrent state.

## 7. Top five experiments

Common rules: production arguments, both modes, order A B B A, `timing_run.sh`, replay of base1 with the same seeds. "Pass" needs the paired 95 % interval to exclude zero.

1. **MTP catch-up.** Leave a step after Q2 when `step < ncatch - 1`.
   - Pass: identical drafts and replies, and at least 0.12 ms per round less in monitors mode.
   - Reject: any draft differs, or less than 0.12 ms.
2. **N=4 template for `ssm_out` and `qsa o` inside n3** (offer to V6). `ab.py --ns 3 --ctx 131344 --lens 4096,32768`.
   - Pass: at least 0.25 ms less per N=3 pass, identical logits.
   - Reject: less, or other phases take back more than half.
3. **Refill gate.** The policy thread starts no copy while a draft runs.
   - Pass: at least 0.2 ms per round less in monitors mode, and missed selections per round up by at most 2 %.
   - Reject: either fails. If the draft constant stays at 0.42 ms, the cause is not the refills.
4. **`--engram-prestage`,** warm table, no code change.
   - Pass: at least 0.05 ms per round in both modes. Then build the version that launches first.
   - Reject: less than 0.05 ms, or major faults appear.
5. **56 and 60 workgroups with monitors,** with approval for display testing: `python3 bench/results/displaytune/run.py bench/results/displaytune/v8_wg.jsonl 4 wg52=5120:52 wg56=5120:56 wg60=5120:60`.
   - Pass: at least 2 % faster over 4 pairs, no amdgpu fault, no visible stutter.
   - Reject: any of these fails.

Next in line: a CPU simulation of block verification, once V1 has settled the draft temperature. Pass: at least +1 % tokens per round on dumped rows.

## 8. Not verified

- No lever was built or timed. Lever 1 rests on reading the kernel.
- The base1 replay is one session of 8 requests per mode (1,047 and 607 rounds). Its monitors arm ran 52 workgroups and 119 slots.
- Real monitors requests are slower than the replay (verify 22.09 ms median at 91.7 misses, against a mean of 20.03 at 73.3). Misses explain about 1.1 ms of that; the rest is open.
- A few dashboard requests show stalls (draft up to 136.83 ms, verify up to 109.39 ms per round on average). Cause unknown.
