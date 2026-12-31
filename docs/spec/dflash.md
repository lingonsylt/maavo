# DFlash2 drafter for Qwen4-35B-A3B (spec, task M8.1)

Sources: the drafter GGUF (metadata and tensor list read with `maavo-inspect`), llama.cpp build 13042 (`ref/llama.cpp`, MIT: `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `src/models/qwen4exp.cpp` `hc_stream_mean`, `common/speculative.cpp` `common_speculative_impl_draft_dflash` and `_dflash2`, `conversion/qwen.py` `DFlashModel`), and the Unsloth `MTP/README.md` and `DFLASH_NOTICE`. The CPU reference of this spec is `src/models/qwen4/ref/dflash.{h,cpp}`; the study is `src/models/qwen4/tools/ref/dflash_study.{h,cpp}`. Tags as in the master plan: **[FILE]** read from the GGUF, **[LLAMA]** read from llama.cpp source, **[MEASURED]**, **[OPEN]**.

## 1. The file

| Item | Value |
|---|---|
| Name | `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` in `unsloth/Qwen4-35B-A3B-GGUF` (the plan's name is right). Also in the repo: `dflash-Qwen4-35B-A3B-Q4_K_M.gguf` (240,357,440 B) |
| Size, sha256 | 431,124,544 B; sha256 `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c`, equal to the Hugging Face LFS oid (HF API, 2026-12-12). Local: `~/ai/models/gguf/unsloth-qwen4/MTP/` (+ `.sha256`, README, NOTICE, LICENSE) |
| Origin | A conversion of `RadixArk/Qwen4-35B-A3B-Dflash2` (revision `162f0a55…`), Apache-2.0, weights "converted and quantized, not otherwise modified" (`DFLASH_NOTICE`). So **the plan's "DFlash drafter" is the DFlash2 variant** (`general.tags`: speculative-decoding, dflash2, qwen4), not the plain DFlash of arXiv:2602.06036 |
| Tensors | 81: 6 global + 15 per layer x 5 layers. Weights Q8_0 (420,172,800 B of tensors), norms and conv bases F32 |
| Own embeddings / output head | **none**. It uses the target's `token_embd` and `output.weight` (llama.cpp: `get_tok_embd`, `get_lm_head`; no `d2t`, so the draft vocabulary is the full 248,320) |

## 2. Hyperparameters [FILE]

5 layers, n_embd 2048, FFN 6144 (SwiGLU), 16 query heads, 2 KV heads, head dim 128, RoPE NeoX over all 128 dims, base 1e7 (`rope.dimension_sections [64,0,0,0]` makes llama.cpp pick M-RoPE type, which with only the temporal section equals plain NeoX RoPE at the token position), RMSNorm eps 1e-6, `block_size` **8** (anchor + 7 mask tokens), **causal** block attention (`attention.causal = true`), **sliding window 2048 on all 5 layers**, conv kernel 2, conv group size 16 (128 groups), selector rank 256, selector top-k 16, `logit_scale` 1, no softcapping, no embedding scale. `target_layers = [20, 24, 28, 32, 36]`, mask token id 248077 (`tokenizer.ggml.mask_token_id`), EOS 248046.

## 3. Which target states it conditions on

- `target_layers` are **layer-input indices** in llama.cpp's numbering: the input of layer L is the output of layer L-1 (the converter writes `HF target_layer_ids + 1`, so the HF ids are 19, 23, 27, 31, 35). The tap is taken at the start of layer L, before that layer's PLE/engram injection [LLAMA `qwen4exp.cpp:507-512`].
- Layers 20, 24, 28, 32, 36 are GDN blocks' inputs or outputs as the pattern 3xGDN + 1xQSA dictates; the drafter does not care.
- **Stream handling, corrected 2026-12-29 [MEASURED]:** the feature of layer L is the vector its attention reads: `a = 1/4 sum_s sigm(up_s) * norm_s * H_s` after the layer's hyper-connection mix (`hc_attn`), not the plain mean of the 4 streams. llama.cpp's `hc_stream_mean` and our M8.1 study used the plain mean, which made the drafter look much worse than it is. RadixArk's checkpoint was trained on the mixed vector (found by [qwen4-mtp-chaintune](https://github.com/zengjiajun0623/qwen4-mtp-chaintune) and [Strata](https://github.com/Niko1221/Strata), section 13 of its `docs/QWEN4_35B.md`). On `chat_1` with UD-IQ2_XXS the accepted length + 1 at N = 8 goes from 3.599 to 5.108. The study tool uses the mixed vector now.
- The five 2048 vectors are concatenated in `target_layers` order into 10,240 floats per position.
- Cost to the target: 5 x 2048 floats per token (F16: 20 KB), written while the target runs. Zero extra target compute, no extra tensors read.

## 4. Context K/V (injection), once per target position

```
g   = rmsnorm( fc @ feats[10240] ) * enc.output_norm        # fc: Q8_0 [10240 -> 2048]
for each drafter layer l:
    K = wk_l @ g ; V = wv_l @ g                              # [256] each (2 kv heads x 128)
    K = per_head_rmsnorm(K) * attn_k_norm_l ; K = rope(K, pos)   # V is raw (no norm: wv exists)
    cache_l[pos] = (K, V)
```
The context cells hold the target positions strictly before the anchor. Note the injected K/V do **not** go through `attn_norm_l` or the convolution. With the sliding window of 2048 each layer needs only a 2048-cell ring: 5 layers x 2 (K,V) x 256 values = 2,560 values = 5 KB per cell in F16, 10 MB for the ring [derived].

## 5. The block forward (one pass, all 7 drafts in parallel)

Input tokens `[x_p, MASK, ..., MASK]` (B = 8) at positions `p .. p+7`, where `x_p` is the last verified token (the "anchor": sampled by the target but not yet consumed by it). Embeddings come from the target's `token_embd` (mask id 248077 uses its own row), no norm, no scale.

Per layer `l` (all matrices Q8_0), with `X` the running `[8 x 2048]`:
```
N   = rmsnorm(X) * attn_norm
dyn = attn_conv_proj @ N                                     # [2048 -> 512]
Nc  = conv(N, dyn, attn_conv_base, side 0)
Q = wq Nc (16 heads) ; K = wk Nc ; V = wv Nc (2 heads)
Q,K = per-head rmsnorm * q_norm / k_norm ; RoPE(positions p..p+7)
A   = causal sliding-window attention: query t sees context cells [max(0,p+t-2047), p) and block cells 0..t ; scale 1/sqrt(128); GQA 8:1
O   = wo A
O   = conv(O, dyn, attn_conv_base, side 1)                   # same dyn, second side
Y   = X + O
F   = rmsnorm(Y) * ffn_norm ; fdyn = ffn_conv_proj @ F
Fc  = conv(F, fdyn, ffn_conv_base, side 0)
D   = down( silu(gate Fc) * up Fc )
D   = conv(D, fdyn, ffn_conv_base, side 1)
X   = Y + D
```
`conv(x, dyn, base, side)`: depthwise, kernel 2 over the **block's token axis only** (left zero padding, the first token has no left neighbour): `y[t][c] = sum_{tap<2} (dyn[t][g(c) + 128*(tap + 2*side)] + base[side][tap][c]) * x[t-tap][c]`, `g(c) = c / 16`. The dynamic part is a per-token, per-group coefficient predicted from the pre-conv activations (`conv_proj`), the static part is `conv_base` (`[2048, 2, 2]` F32 = channel, tap, side).

After 5 layers: `h = rmsnorm(X) * output_norm`. Logits of block positions 1..7: `output.weight @ h` using the **target's output head** (the same tensor the trunk uses; nothing else shared). Position 0's output is not used.

Because attention and the conv are causal, **the first N-1 drafts of the 7-draft block are identical to those of a block of N tokens**, so one forward serves every verify window N <= 8 (checked by construction, llama.cpp clamps drafts to `block_size - 1 = 7`).

## 6. The selector: from logits to draft tokens

Plain DFlash would take the argmax of each position's logits. DFlash2 instead walks a lattice over the top-16 candidates [LLAMA `build_dflash2_selector`, `common_speculative_impl_draft_dflash2::draft`]:
```
cand_i  = ids of the 16 largest logits of block position i          (i = 1..7)
unary_i[k] = logit_i[cand_i[k]]
gate_i  = selector_hidden @ h_i                                      # [2048 -> 256]
pred_0  = anchor token x_p ; pred_i = the token chosen at position i-1
score_i[k] = selector_successor[cand_i[k]] . ( selector_predecessor[pred_i] * gate_i ) + unary_i[k]
draft_i = cand_i[argmax_k score_i[k]]   (greedy walk; conf_i = 1 / sum_k exp(score_k - score_max))
```
`selector_predecessor` and `selector_successor` are Q8_0 `[256 x 248320]` tables (67.5 MB each), only 1 + 16 rows per position are read. llama.cpp computes all 16 x 16 pair scores but the greedy walk reads one row of 16 per position. Drafting stops early if `conf_i < p_min` (llama.cpp default parameter, our study records conf and applies thresholds offline). In greedy mode the walk is deterministic; DFlash2 can also sample from the walk's softmax for exact rejection sampling (llama.cpp hands `q` to the verifier), **not studied here**.

## 7. How verification treats the block

Standard greedy speculative verification [LLAMA]: the target runs one pass over `[x_p, d_1 .. d_m]` (N = m+1 tokens, `eval_window`), accepts the longest prefix with `d_j == argmax` of the target's logits at the previous position, emits one more token (the target's own at the first mismatch, or the bonus after the last draft): `accepted + 1` tokens per round. The target's activations at the accepted positions (layers 20/24/28/32/36 inputs) are then injected into the drafter's context and the next round starts at the new last token. Rejected positions' drafter cells were never stored (block K/V are transient), so the drafter needs **no rollback**; the target needs the GDN rollback of M3.4/M5.2.

## 8. Cost of one round (from the file)

Weight bytes read per round (Q8_0 as shipped): layers 5 x 52.446 MB = 262.231 MB (per layer: attention 10.027 MB, convs 2.294 MB, FFN 40.108 MB, norms 0.017 MB) plus the head: `V x row_bytes` for the rows shared by all 7 positions (the head is read once, 7 token columns). Plus injection of the accepted tokens: fc 22.282 MB + 5 x (wk + wv) 1.114 MB = 27.853 MB read once per round. Exact figures are in the M8.1 report (section 5).

## 9. Open items

1. Closed: RadixArk did not train with the stream mean (section 3).
2. Behaviour beyond the trained block (N > 8) is not supported by llama.cpp (clamped); the study can run longer blocks but the drafter was not trained for them.
3. Closed: acceptance at temperature 1 is in `docs/reports/drafting_2026-12.md`.
4. The drafter was trained against the BF16 target; its acceptance against IQ2_XXS/IQ4_XS trunks is what the study measures.
