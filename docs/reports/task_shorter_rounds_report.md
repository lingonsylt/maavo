# Shorter rounds: drafts, attention blocks, routers (2026-12-30)

Six changes to the decode kernels and one to the draft gate. Raw data: `bench/results/hotpath/` (D/), this machine only.

## Result

Production against the new build on the same passes: all experts resident, 16K positions, monitors settings, regular model, two processes each in the order A B B A in one lock hold (`D/ab3_sr_*.log`):

| | before | now | |
|---|---|---|---|
| pass of 1 token | 4.915, 4.936 ms | 4.783, 4.761 ms | -3.1% |
| of 2 tokens | 5.811, 5.804 | 5.664, 5.712 | -2.1% |
| of 3 tokens | 6.786, 6.833 | 6.665, 6.578 | -2.8% |
| of 4 tokens | 7.898, 7.889 | 7.475, 7.478 | -5.3% |
| chain of 3 drafts | 0.711, 0.712 | 0.567, 0.566 | -20.4% |

Whole replies as in production, 8 prompts of 19K to 40K tokens, one seed, the old gate in both builds (`D/srA.*`): 264.58 and 263.77 tokens/s before, 271.88 and 271.87 now. This is not a comparison on equal texts: the two builds write different replies, and the new one's happened to need more missing experts (32.7 per round against 28.3) and to accept more drafts (2.141 tokens per round against 2.085).

## The parts

Passes with all experts resident, 16K positions, 52 workgroups with two streamers, regular model. "Old" and "new" ran in one process in turn, except for the routers.

| change | per pass of 2 tokens | per pass of 4 tokens | per chain of 3 drafts |
|---|---|---|---|
| shares for 50 workgroups, tickets (`D/ab3_bal4.log`) | -62 µs (± 36) | -152 µs (± 63) | -2 µs (± 12) |
| routers in BF16 (two binaries in turn) | 5.764 → 5.693 ms | 7.698 → 7.567 ms | not separate |
| GDN: the state update starts early (`D/ab3_h1.log`, `ab3_w1.log`) | -13 µs (± 41), +8 (± 47) | -84 µs (± 58), -98 (± 64) | none in it |
| drafts: screened head, kept matrices (`D/ab3_j2.log`) | | | 0.72 → 0.655 ms |
| indexer beside q, k, v (`D/ab3_k1.log`, `ab3_k2.log`) | -100 µs (± 42) | -78 µs (± 76) | -132 µs (± 9) |

- **Shares.** Since two workgroups read ahead, 50 compute. Four phases still dealt out their tiles for 52. The projections of the GDN blocks hand out the last tiles by a counter: workgroups that share a WGP are slower than those that have one for themselves.
- **Routers** hold values that were trained in BF16; the files store them as F32. Every pass read 42 MB of zeros. The engine refuses a file whose routers have values that BF16 cannot hold. 41 MB of VRAM less.
- **GDN blocks** (`phase_gdn_in`). The state update needs only q, k, v and beta. The workgroups that finish the projections first start with it, while the others compute the last rows of the gate. For one token per pass nothing changed.
- **Drafts.** The draft head looks for its best rows in a two-bit sketch, as the output head does (17 MiB of VRAM): 18 MB to read per draft instead of 55. With that the matrices of a chain fit into the Infinity Cache together, and its loads keep them there. The full head instead of the sketch costs 276 µs per chain (± 9), the former cache policy 118. For a draft the statistical bound of the sketch carries no risk: the verification knows the distribution that the draft was drawn from.
- **Indexer** (`phase_qsa_in`). Its projections, norms, block scores and top-k were small phases with a grid barrier each. Now 14 or more workgroups do them from beginning to end while the others compute q, k and v.
- **Gate.** Two drafts were verified only if the third was computed as well, and a third always once it was computed. Now two are verified when the product of their largest probabilities reaches 0.6, three from 0.5 on, and the third is computed from 0.85 on instead of 0.7. Simulated on the recorded agent sessions with the present costs of a round: 0.8 to 1.0% less time per token. Not measured on the card: runs of this length cannot resolve one percent. The rule stays exact; a test enumerates every draft path of 60 random models (largest deviation from plain sampling 5.6e-17).

New options: `MAAVO_HEAD=full` (or `--head full`) computes all logits and does without both sketches. `MAAVO_SPEC_GATE` takes four thresholds.

**What got slower:** a request with penalties, without top-k or with a top-k above 48 needs the full draft head, which no longer stays in the cache. An intermediate version took 0.931 ms per chain with it, against 0.72 before; the final one was not measured.

## Tried and dropped

| idea | effect |
|---|---|
| the experts' two phases overlap, as in the GDN blocks (three orders of the work, sorted routes) | 133 µs slower at 2 tokens (± 34), 394 at 4 (± 54); the best variant 33 and 72 slower (± 50, ± 78) (`D/ab3_df3.log`, `ab3_g1.log`) |
| streamers read 8 or 16 MiB further ahead in phases that need little from memory | nothing at 2 tokens, 86 to 206 µs slower at 4 (`D/ab3_w1.log`) |
| weights read ahead in the gaps between the launches of a round: the first 48 MiB of the pass by the draft chain | +0.042 ms per round [+0.020, +0.064] (`D/gr1.*`, `gr2.*`) |
| the chain's 50 MB by the verify kernel, after its result is out | -0.023 ms per round [-0.035, -0.010]; before the decision +0.020 [-0.045, +0.085] |
| waves of the state update that finish leave their phase early | -13 µs (± 48), +23 (± 76) (`D/ab3_i1.log`) |

**Open:** the streamers could read the resident experts of the next block ahead if somebody told them which ones. With a perfect forecast (the routes of the same pass, recorded before) that saved 79 µs per pass of 2 tokens (± 29) and 474 of 4 (± 63) with the window of 24 MiB, and 62 and 111 with 40 MiB. With a forecast that finds three of four experts and adds two wrong ones it saved 31 (± 29) and 19 (± 63), tried only with 40 MiB (`D/ab3_or1.log`). It needs the predictor that would also fetch missing experts ahead of time.

## A stricter test

`window_matches_ops` compared the window kernel with the reference path at the last position only, and a routing near-tie that fell the other way had widened its limit to 2%. Now the reference path takes the experts that the window kernel chose, the test checks that its own router allows each of them, and it compares all positions: logits differ by at most 3.950e-04 (relative rms) at 63 positions, 0 of 25 greedy tokens differ, 2 of 2520 expert choices are not the reference's own, by at most 1.574e-05.

## Checks

- All 24 tests of `ctest` passed on the card (2014 s of test time in four lock holds, build of commit `d6f150d`, the last one that changes code).
- Needles: 6 of 6 found. Prefix reuse: 5 of 5 turns identical, difference of the logits 0.
- Logits against the F32 reference at 20470 positions, passes of four tokens: mean KLD 0.006118, top-1 98.3683% (gate: at most 0.021615, at least 96.590%).
- Sparse attention on the CPU emulator, old flow against new, block selection forced to run: with 2 and 4 tokens per pass and in the draft chain no other token and no other logit. `window_screened_drafts` passed there with the final code.
- Rule of the draft gate: the law of the replies is that of plain sampling to 5.55e-17 in 60 random models (exact enumeration, `sampling_cpu`). A rule that looks at a draft before it decides on it fails the same test by at least 0.00201.
- Twelve tests on the card before the full run, among them both ways of drawing with and without the gate, and the window kernel against the reference model.

## Not measured

- Headless settings, the abliterated model's speed.
- Output quality at 128K positions beyond the needle tests.
- The new gate in real sessions.
