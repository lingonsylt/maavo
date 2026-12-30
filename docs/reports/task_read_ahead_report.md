# Weights read ahead, activations in 16 bits, a smaller recurrent state (2026-12-30)

Five changes to the decode kernels, measured one by one and together. Raw data: `bench/results/hotpath/` (D/), this machine only.

## Result

Sampled rounds as in production (server defaults, monitors settings), regular model, 8 prompts of 19K to 40K tokens, two seeds, every reply twice, order A B B A in one lock hold per seed (`D/fin.*`, `D/fin2.*`):

| | before | now |
|---|---|---|
| tokens/s | 219.88 | **263.12** |
| ms per token | 4.548 | 3.801 (-16.4%) |
| ms per round | 10.184 | 8.161 |
| missing experts per round | 43.8 | 32.3 |

The new arithmetic changes the last bits of the logits, so the two builds write different replies from the same prompt and seed. Part of the difference in tokens per round (2.239 and 2.147) and in missing experts comes from the texts. The parts below were compared on equal replies or equal passes.

## The parts

| change | measured on | effect (95% interval) |
|---|---|---|
| state as base and factors | the same 8 replies (`D/stE.d*`, `stE.f*`) | -0.433 ms per round [-0.465, -0.401] |
| two streamers | the same 8 replies (`D/mm3`) | -0.552 ms per round [-0.590, -0.514] |
| new arithmetic, without streamers | the same passes, all experts resident (`D/ab3_ar1.log`) | -0.103, -0.177, -0.643, -1.018 ms for 1, 2, 3, 4 tokens per pass; draft chain -0.052 ms |
| pipeline shapes, with streamers | the same passes (`D/ab3_f1s.log`) | -0.053, -0.059, -0.068, -0.066 ms |
| 160 cells for the MTP block | the same 8 replies | its misses 1.89 → 0.64 per round, no effect on the time |

- **State as base and factors** (`phase_gdn_step`). The recurrent state of a block is a matrix that every token scales and adds to. A pass used to read 60 MiB of it and to write as much again per token, into a ring of snapshots that made it possible to take tokens back. Now memory holds the state in front of some earlier position and, for each token since, the factors of its update (24 KB per block). A pass repeats the same steps in the same order, so the state has the same bits. About every fifth pass writes it back. The state takes 71 instead of 300 MiB; the expert cache got the difference.
- **Streamers** (`decode_stream.h`). Two workgroups of the grid compute nothing. They read the weights that do not depend on the routing into the Infinity Cache, 24 MiB in front of the pass, while the others are busy with phases that need little from memory. The workers never wait for them. They stand on two WGPs that a grid of 52 leaves to one workgroup each.
- **Arithmetic** (`decode_types.h`). An activation is a 16-bit integer with one step per 32 columns, in two planes of signed bytes. Before, it was two int8 vectors with a step each, and every weight block needed two conversions and multiplications per token. Every tensor type unpacks its weights with fewer instructions, and a sum over the lanes of a wave ends in the one lane that stores it.
- **Pipeline shapes.** With part of the weights in the Infinity Cache, three phases gain from more rows or more steps on their way. Without streamers the same shapes cost 0 to 0.08 ms per pass (`D/ab3_f1n.log`).
- **Fewer phases.** The hidden vectors of the experts are quantized at the end of the gate and up phase instead of in a phase of their own.
- **Attention** splits the cells of a token in the same way on every grid. Until now the logits of long contexts depended on the number of workgroups in the last bits; now they are the same on every grid, with and without streamers.

Settings tried for the streamers, against 2 workgroups, 4 pages on their way per wave, 24 MiB (-0.552 ms per round against none): 20 MiB -0.498, 28 MiB -0.572, 32 MiB -0.524; 1 workgroup -0.344, 3 workgroups -0.410. 24 and 28 MiB cannot be told apart.

## A bug on the way

`round_verify` takes a lower bound for the k-th best logit from the best logits of the workgroups. It used its own number of workgroups as the length of a row, but the window pass writes one value per workgroup that computes, and with streamers these are fewer. The bound could come from another token's row, and the sampler then lost candidates: another token in 1 of 4 replies. Found because replies must not depend on the grid. It never ran in production. `test_gpu_spec_sampling.cpp` now runs every other fused decode with eight streamers and fails without the fix.

## Checks

- KL gate of the decode kernels: mean KLD 0.006250, top-1 98.3879% (limits 0.021615 and 96.590%; before: 0.005586). The difference per chunk is +0.000664 ± 0.001206.
- The logits of 96 positions behind 3000 tokens are the same bits for 1, 2, 3 and 4 tokens per pass, on 52 workgroups and on grids of 45 to 51.
- The kernels ran in the CPU emulator (`tests/emu`) over 48 positions before they ran on the card: no read of memory that nobody has written, no address outside an allocation, the same logits for 1 to 4 tokens per pass.
- All 24 tests of `ctest` passed on the card (2034 s of test time in four lock holds), with the streamers on, as they are by default.
- After the last two changes, times of the phase profile and refusing streamers that the grid cannot carry, only the quick tier ran again: 8 of 8 passed, and `window_failed_pass`, which now checks the refusal.
- Needles: 6 of 6 found. Prefix reuse: 5 of 5 turns give the same logits as a full prefill, bit for bit.

## Not measured

- **A full grid (60 workgroups, headless).** There the streamers are off: they would cost two of 60 workgroups, and nobody has measured what they bring. To measure: `scripts/timing_run.sh build_release/maavo-long --mode ab --ab stream:2 --wgs 60 ...` without a monitor on the card.
- Speed of the abliterated model with these changes.
- Power draw and fan noise.
