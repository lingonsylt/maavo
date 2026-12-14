# Qwen4-35B-A3B UD-IQ4_XS: bytes read per decoded token

Task M1.0. Written 2026-12-11.

**Every number here is DERIVED from the GGUF tensor sizes.** The tensor sizes come
from `qwen4exp_ud-iq4_xs_tensors.tsv`, which was read from the file headers. The
cache sizes come from the cache layout in `qwen4exp_model.md` §3.5 and §3.6.5.
Nothing here was measured. The figures assume:
- one sequence;
- llama.cpp's default cache types (KV and indexer F16, recurrent states F32);
- an engine that reads **only what the math needs**: the selected KV cells, the
  selected expert slices and the lookup rows.

Whether llama.cpp itself touches more than that (for example every KV cell under
the mask) is not known; see the open items at the end.

Units: B means bytes. GiB = 2^30 B. The GiB figures are rounded to 4 decimals for
reading only; the byte counts are exact.

## 1. Fixed part: the same for every token

| Item | Bytes | Derivation |
| --- | --- | --- |
| Trunk dense weights | 2,113,450,496 | sum of every blocks-0..39 tensor except `ffn_*_exps`, plus `output.weight` and `output_hc_*`; excludes `token_embd` and `per_layer_token_embd` |
| Routed experts, 40 layers × 8 | 545,259,520 | 320 × 1,703,936 (gate 557,056 + up 557,056 + down 589,824 per expert) |
| token_embd row | 1,408 | 2048 / 256 = 8 Q5_K blocks × 176 B |
| Engram rows | 1,152 | 16 rows × (128 / 32 = 4 IQ4_NL blocks × 18 B) |
| **Weights + lookups** | **2,658,712,576** (2.4761 GiB) | |

Breakdown of the trunk dense weights:

| Class | Bytes |
| --- | --- |
| GDN (30 layers: attn_qkv_gate, ssm_out, ssm_beta_alpha, conv, a, dt, norm) | 794,565,120 |
| output.weight (Q6_K) | 417,177,600 |
| hc_* mixers (40 layers × 2) | 321,290,240 |
| QSA attention (10 layers: q, k, v, output, norms) | 289,689,600 |
| Shared experts (40 layers) | 133,693,440 |
| Routers, F32 (40 × 2,097,152) | 83,886,080 |
| PLE module (block 1) | 42,106,880 |
| QSA indexer projections and norms (10 layers) | 26,224,640 |
| output_hc_* | 4,489,216 |
| ffn_gate_inp_shexp (40 × 8,192) | 327,680 |
| **Total** | **2,113,450,496** |

**Recurrent state**, F32, per sequence: read once and written once per token.

| State | Bytes |
| --- | --- |
| GDN S, 30 × [128, 128, 32] F32 | 62,914,560 (30 × 2,097,152) |
| GDN conv, 30 × [3, 8192] F32 | 2,949,120 (30 × 98,304) |
| PLE conv history, 9 × 8192 F32 | 294,912 |
| **Total read** (the same amount is written) | **66,158,592** (0.0616 GiB) |

## 2. Context-dependent part: QSA KV and indexer, 10 layers

The new token has rank r = D, where D is the number of tokens already in context.

- Visible complete blocks: `pools = floor((D+1)/4)`.
- Tail: `(D+1) mod 4` cells.
- Selected cells: `min(pools, 512)·4 + tail`.

Per layer, the token reads:
- the pooled key slot of every visible block (indexer scan, 128 F16 = 256 B each);
- K and V (F16, 2 heads × 256 = 1,024 B each, so 2,048 B per cell) of every
  selected cell.

| Depth D | pools | Selected cells | Indexer scan per layer | K+V per layer | **10 layers** |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 1 | 0 | 2,048 | **20,480** |
| 32,768 | 8,192 | 2,049 | 2,097,152 | 4,196,352 | **62,935,040** (0.0586 GiB) |
| 131,072 | 32,768 | 2,049 | 8,388,608 | 4,196,352 | **125,849,600** (0.1172 GiB) |

- **The K+V term stops growing once the token sees 512 or more blocks** (D ≥ 2047).
  It is then at most 2,051 cells × 2,048 B = 4,200,448 B per layer.
- **The indexer scan grows as D/4.**
- At D = 32,768 and D = 131,072 the tail is 1 cell, because (D+1) mod 4 = 1.

## 3. Totals per decoded token (trunk only, no MTP)

| Depth | Weights + lookups + KV | + recurrent state read | GiB (last column) |
| --- | --- | --- | --- |
| 0 | 2,658,733,056 | 2,724,891,648 | 2.5378 |
| 32K (32,768) | 2,721,647,616 | 2,787,806,208 | 2.5963 |
| 128K (131,072) | 2,784,562,176 | 2,850,720,768 | 2.6549 |

**Writes per token**, not included in the table above:
- 66,158,592 B of recurrent state.
- Per QSA layer: 2,048 B of K+V and 256 B of raw indexer key. Every 4th token also
  writes a 256 B pooled key and reads the block's 4 raw keys (1,024 B).
- Total over 10 layers: 23,040 B on most tokens, plus 12,800 B on block-completing
  tokens.

**Share of the total at depth 0:**
- Routed experts: 545,259,520 / 2,724,891,648 = 20.0%.
- Trunk dense weights: 77.6%.
- Recurrent state: 2.4%.

**Dense weights dominate per-token reads.** Plan §4.2 already treats the ~2.1 GB dense
set as VRAM-resident. What streams over PCIe is only the expert slices that miss the
VRAM expert cache: at most 545,259,520 B per token.

## 4. MTP draft step (block 40 plus the shared head), per drafted token

| Item | Bytes |
| --- | --- |
| Block 40 non-expert weights (Q5_K, F32 norms, BF16 indexer) | 40,238,080 |
| Block-40 experts, 8 × 2,162,688 (Q5_K) | 17,301,504 |
| output.weight (full head, shared with the trunk) | 417,177,600 |
| token_embd row | 1,408 |
| **Total** | **474,718,592** (0.4421 GiB) |

The MTP block's KV and indexer reads add one QSA layer's worth of reads (§2 divided
by 10). It has no recurrent state.

**The full output head is 88% of an MTP step.**

## 5. Verifying a batch of k+1 tokens (speculative verify, prefill)

- Dense weights are read once per ubatch.
- Routed experts: per layer, the union of the experts chosen by the batch's tokens.
  This lies between 8 and min(8·(k+1), 256) distinct experts.
- For k = 3 (llama.cpp's default `n_max`), 4 tokens per verify:
  - Worst case (no shared experts): 4 × 545,259,520 = 2,181,038,080 B of experts.
  - Plus 2,113,450,496 B dense.
  - Plus 4 × the lookups and KV reads.
- The real union depends on how often consecutive tokens pick the same experts.
  That is not known until routing is measured (plan task M2.x).

## 6. Not covered, or open

- **Activations, logits, and the 256-wide router outputs.** Per token these are KB
  to low MB (logits are 248,320 × 4 B = 993,280 B), so they are not in the tables.
- **Whether llama.cpp's HIP flash attention reads every KV cell up to `n_kv`
  under the −inf mask.** If it does, llama.cpp's real KV reads at depth D are
  about 10 × D × 2,048 B (plus the indexer scan), not the selected-cell figure.
  Not traced.
- **The padded pool scan.** `n_pool` is padded to `max(64, roundup64(pools+1))`.
  The padded rows are masked; whether llama.cpp's kernel still reads them was not
  checked. It is at most 64 × 256 B = 16 KiB per layer.
- **The IQ3_XXS and IQ2_XXS builds are not on disk.** Their figures are not
  derived. Only the expert and dense byte totals change; the cache terms are the
  same.
- **No tokens-per-second figure is given**, because no bandwidth has been measured
  for this task. Divide these byte counts by the measured bandwidth of each tier.
