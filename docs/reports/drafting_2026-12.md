# Drafting: what is new, and what helps here (2026-12-28 and 29)

Goal — research the newest draft models and techniques for speculative decoding, compare them with what maavo has, and build what makes it faster. Raw data: `bench/results/draft26/` (D/ below, this machine only).

## Result

- **New in the engine: drafts copied from the text** (`MAAVO_SPEC_COPY`, on in production with a match of 24 tokens). Rewriting a file from the prompt takes 3.24% less time per token (159.8 to 165.1 tokens/s, monitors settings). Agent sessions and chat are unchanged, because they almost never repeat 24 tokens.
- **None of the four published draft models I measured beats the MTP block we ship**, on this card and with the server's default sampling. The best one for agent work, a DFlash2 drafter, would make it about 5% slower (measured acceptance, simulated rounds).
- **Our earlier study of DFlash2 used the wrong features.** The corrected drafter is much better (5.108 instead of 3.599 tokens per round of 8 on `chat_1`), but the conclusion stands.
- **A 4th draft token is rejected.** It was the open item in `docs/STATUS.md`.

## What maavo had

MTP chain of up to 3 drafts with exact rejection sampling, windows of 1 to 4 tokens, a confidence gate, draft and verification in one chain on the GPU (`round_2026-12.md`). Production round, fitted from the logs of the final December build:

| ms | monitors settings | headless |
|---|---|---|
| draft, first step / each further step | 0.596 / 0.507 | 0.527 / 0.450 |
| each further catch-up token | 0.082 | 0.084 |
| window of 2 / 4 tokens | 12.40 / 18.92 | 11.08 / 15.48 |

Drafting is 5 to 10% of a round. A drafter that is only cheaper cannot gain much; it has to be accepted more often.

## Survey

| | What it is | Verdict here |
|---|---|---|
| [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | drafts 7 tokens in one pass from 5 layers of the target | measured, below MTP |
| [incoai DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | the same, trained further on long contexts | measured, best DFlash2 on agent work, below MTP |
| [zjj1993 ChainTuned v5](https://huggingface.co/zjj1993/Qwen4-35B-A3B-MTP-ChainTuned), Scientist42 full256-opd | the MTP block trained further | measured, below the shipped block at temperature 1 (3 drafts: 2.9152 and 2.9714 tokens per round against 3.0688) |
| [DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (arXiv 2611.37561) | an MTP block that drafts by diffusion | not measured |
| RedHatAI and san-digital DFlash2 | other DFlash2 trainings | not measured |
| [DSpark, LiliCorr](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) | newer drafter types in llama.cpp | no Qwen4 checkpoint found |
| [Strata](https://github.com/Niko1221/Strata) | DFlash2 by default, and windows of 12 to 64 tokens copied from the prompt | copying adopted in our form, see below |
| Block verification, adaptive tree and length policies (several papers) | better use of the same drafts | block verification was measured in December: under 1% |

## DFlash2, corrected

The drafter reads the target's state at five layers. llama.cpp and our M8.1 study average the four hyper-connection streams. The checkpoints were trained on the attention input after the hyper-connection mix ([chaintune](https://github.com/zengjiajun0623/qwen4-mtp-chaintune), Strata `docs/QWEN4_35B.md` section 13). `docs/spec/dflash.md` section 3 and the CPU reference are corrected.

Greedy, UD-IQ4_XS, tokens per round for windows of 2, 3, 4 and 5 (CPU reference):

| | DFlash2 | MTP |
|---|---|---|
| chat_1 | 1.885 2.630 3.269 3.812 | 1.904 2.665 3.293 3.782 |
| code_1 | 1.850 2.533 3.065 3.482 | 1.844 2.499 2.976 3.313 |
| math_1 | 1.944 2.805 3.585 4.289 | 1.937 2.786 3.515 4.134 |

Greedy it is a tie. The server samples at temperature 1, and there DFlash2 loses. Probability that a draft and all before it are accepted:

| | MTP, drafts 1 to 4 | RadixArk | incoai |
|---|---|---|---|
| agent sessions (16 requests, 2728 positions) | .839 .676 .541 .435 | .724 .480 .302 .189 | .786 .580 .413 .298 |
| one chat prompt (243 positions) | .753 .488 .303 .169 | .747 .483 .299 .190 | .766 .495 .305 .201 |
| one code edit (293 positions) | .987 .979 .969 .956 | .997 .990 .961 .914 | .992 .984 .959 .918 |

I also built the drafter on the GPU: 1.19 to 1.20 ms for 7 drafts, 384.2 MiB of VRAM, 1612 of 1640 and 2031 of 2039 greedy drafts equal to the CPU reference. With these numbers in the round model (simulated, not run in the server): agent work +4.9% (monitors settings) and +5.4% (headless) time per token with the better drafter, code edits -1.9 to -9.8%. The VRAM would also cost cache slots, which the model leaves out.

## Windows of more than 4 tokens

Needed for a 4th MTP draft and for long copies. Built for up to 8 tokens; the logits are identical to those of windows of 1 to 4 (same hash over 840 positions).

| tokens per window | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| ms per pass, monitors settings, 16K context | 18.0 | 22.7 | 26.3 | 29.8 | 34.5 |

Every further token costs about 4 ms, against about 3 ms per token up to 4, and a token must be accepted almost always to pay for that. (These kernels use the plain launch, which costs about 0.9 ms per pass. Headless was not measured.)

- **4th MTP draft** (simulated with these times): monitors settings +0.4 to +4.4% time per token, headless at best -0.27% on agent work and -0.36% on edits. The headless window time was assumed. Rejected. The December estimate of -3.7 to -8.4% on edits assumed 2.5 to 3.4 ms for the 5th token; it costs 4.7.
- **Copies of 7 tokens** (simulated): edits -11.7% with the monitors settings, but only -5.6% headless, less than copies of 3.

The code is on the branch `parked/dflash2-gpu`.

## Copied drafts

When the last 24 tokens occurred before in the prompt or the output, the round verifies the 3 tokens that followed them there. The MTP block drafts nothing and only takes the new tokens into its cache.

- **Finding:** `src/core/copy_draft.h`, a hash of the last 24 tokens and a table of 2^20 end positions, checked token by token. 0.6 ms once per request at most, 0.15 µs per round (measured up to 128,000 tokens). The result depends on the text only, so a paused request continues with the same drafts.
- **Exactness:** a copied draft has no draft distribution. It is accepted when it equals the token that plain sampling draws from that row with the same random number. Copied rounds therefore give the very tokens of plain sampling, which the test checks (`spec_copied_drafts`: 560 rounds with right and wrong drafts, 7 sampling settings, fused, ordinary and after a forced overflow, state included).
- **Why 24:** on recorded replies, agent and chat text never matched 24 tokens, and with 12 or 16 the wrong copies cost 0.2 to 0.4% there. Edits copy in 77% of the rounds, and 98% of the copies are accepted whole.
- V1 rejected lookup drafts (at most -0.44%) because it looked at agent sessions only. That result holds; the gain is on edits.

**A/B, monitors settings.** Main's production build (m), the new build with copying off (a) and on (b), 4 repetitions with changing order in two lock holds, load 2.05 to 3.92. Per repetition 6 file rewrites of 300 tokens, 6 agent turns and 12 chat prompts of 150 tokens, the server's default sampling. Mean over the repetitions, 95% interval:

| time per token | b against m | a against m | tokens/s m, a, b |
|---|---|---|---|
| file rewrites | **-3.24%** [-3.42, -3.06] | +0.06% [-0.22, +0.33] | 159.8, 159.7, 165.1 |
| agent turns | -0.02% [-0.53, +0.48] | +1.09% [-2.97, +5.15] | 133.3, 131.8, 133.3 |
| chat prompts | -0.16% [-0.67, +0.36] | -0.04% [-0.16, +0.08] | 138.3, 138.3, 138.5 |

- m and a ran identical rounds in all 4 repetitions, so the build without copying costs nothing.
- The +1.09% is one stall of about 200 ms in the first round after a prefill, in a round without copying. The run before had one in the same place, with copying on. Older logs hold one more, from December. The cause is not known.
- In a normal edit only part of the reply repeats, so a session gains less than 3.24%. The replies here were the first 300 tokens of complete files.

Raw: D/ab_copy2, `ab_copy.sh`, `ab_copy_an.py`.

**What a copied round costs.** The simulation promised -5.8%. A copied round saves the drafting (about 1.8 ms), but its window is slower than that of a drafted round. Measured on edits, rounds of 3 drafts after the 30th round of a reply (D/dbg):

| copied round | ms |
|---|---|
| window queued right behind the MTP catch-up (first version: edits -1.58%, D/ab_copy) | 21.83 |
| host waits for the catch-up first (**kept**) | 21.44 |
| no catch-up at all (not usable, lower bound) | 21.33 |

I did not establish why the queued window is slower.

## Not done

- Headless was not measured for the copied drafts. The simulation says a similar gain there.
- DMTP was not tried.
- The abliterated model was not measured.
