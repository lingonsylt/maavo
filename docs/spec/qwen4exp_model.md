# Qwen4-35B-A3B ("qwen4exp") exact model specification

Task M1.0. Written 2026-12-11 by a research sub-agent.

**Source of truth:** the llama.cpp fork in `ref/llama.cpp` (Unsloth fork, build
13042, MIT), plus the GGUF headers of
`unsloth/Qwen4-35B-A3B-GGUF` snapshot `85a51187d937d87d799be9a10fa30732ee31432c`
(`UD-IQ4_XS/…-00001-of-00002.gguf` 20,516,282,464 B, `…-00002-of-00002.gguf`
11,520,258,240 B, `mmproj-BF16.gguf` 902,822,144 B), read with gguf-py on 2026-12-11.

**How to read the references:**
- `path:line` points into `ref/llama.cpp`.
- `qwen4exp.cpp` means `ref/llama.cpp/src/models/qwen4exp.cpp`.
- GGUF keys are given verbatim.

Nothing in this document was measured or run. It was derived by reading the code
and the file headers. Anything that could not be pinned down is listed in section 8
as open, not guessed.

Companion files, in this directory:
- `qwen4exp_ud-iq4_xs_tensors.tsv`: all 912 tensors with type, shape, bytes and offset.
- `qwen4exp_chat_template.jinja`: the chat template copied byte for byte from the
  GGUF (11,373 bytes).
- `qwen4exp_bytes_per_token.md`: decode byte accounting.

## 0. Conventions

- **Shapes** are written in ggml order `[ne0, ne1, …]`: `ne0` is the contiguous
  dimension.
- **Matrices:** a weight `W` of shape `[n_in, n_out]` maps `x ∈ R^n_in` to
  `W·x ∈ R^n_out`, so `(W·x)[o] = Σ_i W[i, o]·x[i]`. Row `o` of the stored data is
  the `n_in` contiguous values, quantized along `n_in`.
- **One sequence** of text tokens is assumed, starting at position 0, so a token's
  position `p` equals its rank `r` in the sequence. Section 3.10 covers what
  changes otherwise.
- `eps = 1e-6`: GGUF `qwen4exp.attention.layer_norm_rms_epsilon` = 9.999999974752427e-07,
  the float32 value of 1e-6. Every RMSNorm in the model uses it. The GDN L2 norm
  uses it too, in the form shown in 3.5.
- **Elementwise functions:**
  - `rmsnorm(x) = x / sqrt(mean(x²) + eps)`.
  - `sigmoid(x) = 1/(1+exp(-x))` (`ggml-cpu/unary-ops.cpp:31`).
  - `silu(x) = x/(1+exp(-x))` (`ggml-cpu/vec.h:1090`).
  - `softplus(x) = x > 20 ? x : log1p(exp(x))` (`ggml-cpu/unary-ops.cpp:80`).
  - `sgn(0) = 0` (`unary-ops.cpp:7`).
- **The 4-stream residual:** `H` is the per-token residual. It has shape
  `[2048, 4]`: 4 streams `H[s] ∈ R^2048`, flattened stream-major as
  `H_flat[s·2048 + i]`, 8192 values.

## 1. Hyperparameters

Shard 1 holds 70 KV pairs (`GGUF.kv_count` = 70) and 911 tensors. Shard 2 holds 3
KV pairs (`split.no` = 1, `split.count` = 2, `split.tensors.count` = 912) and 1
tensor. All keys and values are listed below. The only items abbreviated are the
vocabulary arrays and the chat template; the template is in the companion file.

| Key | Value | What it controls (code that reads it) |
| --- | --- | --- |
| general.architecture | `qwen4exp` | selects `llama_model_qwen4exp` (`src/llama-model.cpp:388`) |
| general.type | `model` | |
| general.name | `Qwen4-35B-A3B` | |
| general.size_label | `256x23B` | label only |
| general.license | `apache-2.0` | |
| general.quantized_by / repo_url / tags | `Unsloth` / `https://huggingface.co/unsloth` / `['unsloth']` | |
| general.sampling.top_k | 20 (INT32) | default sampler (`common/common.cpp:1240`), section 6 |
| general.sampling.top_p | 0.949999988079071 (F32) | same |
| general.sampling.temp | 1.0 (F32) | same |
| general.quantization_version | 2 | |
| general.file_type | 30 | ggml `LLAMA_FTYPE` 30 = IQ4_XS (label; per-tensor types are what count) |
| quantize.imatrix.file | `Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf` | provenance |
| quantize.imatrix.dataset | `unsloth_calibration_Qwen4-35B-A3B.txt` | provenance |
| quantize.imatrix.entries_count / chunks_count | 632 / 93 | provenance |
| qwen4exp.block_count | 41 | `n_layer_all` = 41; `n_layer()` = 40 trunk layers; block 40 is MTP (section 2.4) |
| qwen4exp.nextn_predict_layers | 1 | one MTP block (`n_layer_nextn`, asserted in `qwen4exp.cpp:592`) |
| qwen4exp.context_length | 1048576 | training context, `n_ctx_orig_yarn` |
| qwen4exp.embedding_length | 2048 | `n_embd`, width of one residual stream |
| qwen4exp.attention.head_count | 16 | QSA query heads |
| qwen4exp.attention.head_count_kv | 2 | QSA KV heads (GQA 8:1) |
| qwen4exp.attention.key_length / value_length | 256 / 256 | QSA head dim |
| qwen4exp.rope.dimension_count | 64 | `n_rot`: rotary dims per head (partial rotary, 64 of 256; 64 of 128 for the indexer) |
| qwen4exp.rope.dimension_sections | [11, 11, 10, 0] | IMRoPE sections (3.6.4) |
| qwen4exp.rope.freq_base | 10000000.0 | RoPE base |
| qwen4exp.attention.layer_norm_rms_epsilon | 9.999999974752427e-07 | every RMSNorm eps |
| qwen4exp.expert_count | 256 | routed experts per MoE layer |
| qwen4exp.expert_used_count | 8 | top-k experts |
| qwen4exp.expert_feed_forward_length | 512 | routed-expert FFN width |
| qwen4exp.expert_shared_feed_forward_length | 512 | shared-expert FFN width |
| qwen4exp.ssm.conv_kernel | 4 | GDN causal conv kernel |
| qwen4exp.ssm.state_size | 128 | GDN head dim (K and V) |
| qwen4exp.ssm.group_count | 16 | GDN Q/K heads |
| qwen4exp.ssm.time_step_rank | 32 | GDN V heads (= number of gates/betas) |
| qwen4exp.ssm.inner_size | 4096 | GDN value width = 32·128 |
| qwen4exp.attention.recurrent_layers | [T,T,T,F] × 10, then F | `is_recr`: block il is GDN if true, QSA otherwise; block 40 (MTP) is false |
| qwen4exp.full_attention_interval | 4 | fallback only; unused since `recurrent_layers` is present (`qwen4exp.cpp:152`) |
| qwen4exp.hyper_connection.count | 4 | `hc`: residual streams |
| qwen4exp.hyper_connection.low_rank | 256 | `hc_lr`: rank of the stream-gate MLP |
| qwen4exp.attention.indexer.head_count | 4 | indexer query heads |
| qwen4exp.attention.indexer.key_length | 128 | indexer head dim |
| qwen4exp.attention.indexer.top_k | 2048 | token budget; 2048/4 = 512 blocks |
| qwen4exp.attention.compress_ratios | [0,0,0,4] × 10, then 4 | QSA block size `kpool` = 4 tokens (one value for the whole model, `qwen4exp.cpp:65`); 0 = GDN layer |
| qwen4exp.ple.layers | [1] | PLE (engram) injected at block index **1** (0-based; HF `ple_layer_ids` is 1-based, so HF calls it layer 2: `conversion/qwen4exp.py:138`) |
| qwen4exp.ple.ngram_size | 3 | n-grams of size 2 and 3 |
| qwen4exp.ple.heads_per_ngram | 8 | 8 hash heads per n-gram order, so `ple_n_heads` = (3−1)·8 = 16 (`qwen4exp.cpp:116`) |
| qwen4exp.ple.conv_kernel | 4 | PLE depthwise conv kernel (dilation = ngram_size = 3) |
| qwen4exp.ple.eos_token_id | 248044 | token that resets the n-gram window (`<|endoftext|>`) |
| qwen4exp.ple.image_token_id | 248056 | stand-in id hashed for embedding (image) positions (`<|image_pad|>`) |
| qwen4exp.embedding_length_per_layer_input | 128 | `ple_head_dim`: width of one engram row |
| qwen4exp.ple.layer_multipliers | [23703573157769, 20109073645365, 8052911324071] (UINT64) | hash multipliers m[0..2] |
| qwen4exp.ple.head_offsets | [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747] (UINT64) | first table row of each head |
| qwen4exp.ple.head_vocab_sizes | [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339] (UINT64) | rows per head (the modulus) |
| tokenizer.ggml.model | `gpt2` | byte-level BPE |
| tokenizer.ggml.pre | `qwen4` | pre-tokenizer (section 5) |
| tokenizer.ggml.tokens | array[248320] of strings | vocab |
| tokenizer.ggml.token_type | array[248320] of INT32 | 248,044 normal (1), 33 control (3), 243 unused (5) |
| tokenizer.ggml.merges | array[247587] of strings | BPE merges (first: `Ġ Ġ`, `ĠĠ ĠĠ`, `i n`, `Ġ t`, …) |
| tokenizer.ggml.eos_token_id | 248046 | `<|im_end|>` |
| tokenizer.ggml.padding_token_id | 248044 | `<|endoftext|>` |
| tokenizer.ggml.add_bos_token | false | no BOS is added |
| tokenizer.ggml.add_eos_token | false | |
| tokenizer.ggml.clean_spaces | false | |
| tokenizer.chat_template | 11,373-byte Jinja string | section 5.4 |
| split.no / split.count / split.tensors.count | 0 / 2 / 912 (shard 1); 1 / 2 / 912 (shard 2) | multi-shard |

**Keys that are absent, and the defaults llama.cpp uses for them:**
- No `rope.scaling.*`: rope scaling type NONE, `freq_scale` = 1, `ext_factor` = 0,
  `attn_factor` = 1 (`src/llama-context.cpp:309-311`).
- No `attention.scale`: `kq_scale = 1/sqrt(256) = 1/16` (`qwen4exp.cpp:1081`).
- No `expert_weights_scale`: 0, so no router scaling (`llama-hparams.h:149`;
  `llama-graph.cpp`, `w_scale` test in `build_moe_ffn`).
- No `expert_weights_norm_eps`: 0, so the clamp form is used (3.7).
- No `swiglu_clamp_exp`: 0, so no clamping (`llama-model.cpp:1739`).
- No `tokenizer.ggml.bos_token_id`: BOS is never used, because add_bos is false.
- No final-logit softcap: the graph has none.
- No `output_norm` tensor: the final hyper-connection mixer replaces it
  (`qwen4exp.cpp:188`).

**Derived sizes** (`load_arch_tensors`, `qwen4exp.cpp:232-238`):
- GDN: `key_dim` = 16·128 = 2048, `value_dim` = 32·128 = 4096,
  `conv_dim` = 2·2048 + 4096 = 8192.
- Hyper-connections: `hc_dim` = 4·2048 = 8192.
- PLE: `ple_n_heads` = 16, so one PLE vector is 16·128 = 2048 wide.

**Mixed bookkeeping in the converter.** The HF config fields map to GGUF keys like
this (`conversion/qwen4exp.py:120-159`):
- `hc_count`, `hc_lowrank`
- `indexer_n_heads`, `indexer_head_dim`, `indexer_budget` → `top_k`,
  `indexer_compress_ratio` → `compress_ratios`
- `ple_layer_ids` (1-based), `ngram_size`, `heads_per_ngram`, `ple_conv_kernel_size`
- `eos_token_id[-1]` → `ple.eos_token_id`

## 2. Tensor inventory (UD-IQ4_XS)

### 2.1 Weight transforms the converter already applied

The GGUF holds runtime-ready values. Do not re-apply these transforms.

- `ssm_a` = `−exp(A_log)` (`conversion/qwen.py`, `Qwen3NextModel.modify_tensors`).
- Every tensor whose HF name ends in `norm.weight` was stored as `w + 1`, except
  `linear_attn.norm.weight` (= `ssm_norm`, stored raw) (same function).
- The PLE norms (`ple_norm_key/query/conv`) and indexer `q_norm/k_norm` were also
  stored as `w + 1` (`conversion/qwen4exp.py:206-210`).
- So every `*norm*` tensor in the GGUF is a plain multiplicative gamma.
- **GDN V heads are reordered** from grouped order to tiled order
  (`conversion/qwen.py`, `_LinearAttentionVReorderBase`):
  - Grouped: V head j belongs to K head j // 2.
  - Tiled: GGUF V head j belongs to K head **j mod 16**.
  - The reorder applies to the V rows of the qkv projection, the z rows, the
    beta/alpha rows, `ssm_a`, `ssm_dt`, the V channels of `ssm_conv1d`, and the
    input columns of `ssm_out`.
- **Merged weights** (`conversion/qwen4exp.py:220-225`):
  - `hc_*_down_inject` = [down rows 0..255 | inject rows 256..259].
  - `attn_qkv_gate` = [qkv rows 0..8191 | z rows 8192..12287].
  - `ssm_beta_alpha` = [beta rows 0..31 | alpha rows 32..63].
- `indexer.q_proj` / `k_proj` were split from one HF `index_qk_proj`
  (`conversion/qwen4exp.py:199-204`).
- `nextn.eh_proj` = `concat(fc_embedding, fc_hidden)` along the input dimension, so
  input elements 0..2047 multiply the embedding half and 2048..4095 the hidden half
  (`conversion/qwen4exp.py:190-197`).

### 2.2 Global tensors

| GGUF name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| token_embd.weight | [2048, 248320] | Q5_K | 349,634,560 | token embedding; one row is read per token (1,408 B) |
| per_layer_token_embd.weight | [128, 160003584] | IQ4_NL | 11,520,258,048 | engram table, all of shard 2; 16 rows read per token (72 B each) |
| output_hc_norm.weight | [8192] | F32 | 32,768 | final mixer gamma, viewed [2048, 4] (`LLM_TENSOR_HC_HEAD_NORM`, `src/llama-arch.cpp:784`) |
| output_hc_down.weight | [8192, 256] | Q8_0 | 2,228,224 | final mixer down projection |
| output_hc_up.weight | [256, 8192] | Q8_0 | 2,228,224 | final mixer up projection |
| output.weight | [2048, 248320] | Q6_K | 417,177,600 | LM head (not tied) |

The engram table has 160,003,584 rows. The head ranges need only
`max(offset + size)` = 150,002,747 + 10,000,339 = 160,003,086 rows; the converter
padded the rest (`qwen4exp.cpp:199-218`). There is no
`per_layer_token_embd.scale` tensor, so no FP8 scale is applied.

### 2.3 Per-block tensors, blocks 0..39 (the trunk)

The GDN blocks are il ∈ {0,1,2, 4,5,6, …, 36,37,38}: 30 blocks with
`(il+1) % 4 ≠ 0`. The QSA blocks are il ∈ {3,7,…,39}: 10 blocks. The types are
identical across all blocks of a kind in this file. "Bytes" is the per-block size.

**Present in every block (GDN and QSA):**

| Name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| hc_attn_norm.weight | [8192] | F32 | 32,768 | grouped RMSNorm gamma before the token mixer |
| hc_attn_down_inject.weight | [8192, 260] | Q8_0 | 2,263,040 | rows 0..255: low-rank down; rows 256..259: stream inject |
| hc_attn_up.weight | [256, 8192] | Q6_K | 1,720,320 | low-rank up to the per-element stream gate |
| hc_ffn_norm.weight | [8192] | F32 | 32,768 | same, before the MoE |
| hc_ffn_down_inject.weight | [8192, 260] | Q8_0 | 2,263,040 | |
| hc_ffn_up.weight | [256, 8192] | Q6_K | 1,720,320 | |
| ffn_gate_inp.weight | [2048, 256] | F32 | 2,097,152 | router |
| ffn_gate_exps.weight | [2048, 512, 256] | IQ4_XS | 142,606,336 | expert gate projections (557,056 B per expert) |
| ffn_up_exps.weight | [2048, 512, 256] | IQ4_XS | 142,606,336 | expert up projections (557,056 B per expert) |
| ffn_down_exps.weight | [512, 2048, 256] | Q4_K | 150,994,944 | expert down projections (589,824 B per expert) |
| ffn_gate_inp_shexp.weight | [2048] | F32 | 8,192 | shared-expert scalar gate |
| ffn_gate_shexp.weight | [2048, 512] | Q8_0 | 1,114,112 | shared-expert gate |
| ffn_up_shexp.weight | [2048, 512] | Q8_0 | 1,114,112 | shared-expert up |
| ffn_down_shexp.weight | [512, 2048] | Q8_0 | 1,114,112 | shared-expert down |

**GDN blocks only:**

| Name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| attn_qkv_gate.weight | [2048, 12288] | Q5_K | 17,301,504 | [q 2048 \| k 2048 \| v 4096 \| z 4096] |
| ssm_conv1d.weight | [4, 8192] | F32 | 131,072 | depthwise causal conv over the 8192 qkv channels |
| ssm_beta_alpha.weight | [2048, 64] | Q8_0 | 139,264 | [beta 32 \| alpha 32] |
| ssm_dt.bias | [32] | F32 | 128 | dt bias, added to alpha |
| ssm_a | [32] | F32 | 128 | −exp(A_log) |
| ssm_norm.weight | [128] | F32 | 512 | gated RMSNorm gamma, shared by all 32 heads |
| ssm_out.weight | [4096, 2048] | Q8_0 | 8,912,896 | output projection |

**QSA blocks only:**

| Name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| attn_q.weight | [2048, 8192] | Q8_0 | 17,825,792 | per head h: rows [512h, 512h+256) = q, rows [512h+256, 512h+512) = output gate |
| attn_k.weight | [2048, 512] | Q8_0 | 1,114,112 | 2 KV heads × 256 |
| attn_v.weight | [2048, 512] | Q8_0 | 1,114,112 | 2 KV heads × 256 |
| attn_q_norm.weight | [256] | F32 | 1,024 | per-head RMSNorm gamma |
| attn_k_norm.weight | [256] | F32 | 1,024 | per-head RMSNorm gamma |
| attn_output.weight | [4096, 2048] | Q8_0 | 8,912,896 | output projection |
| indexer.q_proj.weight | [2048, 512] | BF16 | 2,097,152 | 4 indexer heads × 128 |
| indexer.k_proj.weight | [2048, 128] | BF16 | 524,288 | 1 indexer key head |
| indexer.q_norm.weight | [128] | F32 | 512 | |
| indexer.k_norm.weight | [128] | F32 | 512 | |

**Block 1 only (the PLE/engram injection):**

| Name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| ple_key.weight | [2048, 8192] | BF16 | 33,554,432 | engram vector (2048) → key for 4 streams |
| ple_value.weight | [2048, 2048] | BF16 | 8,388,608 | engram vector → value |
| ple_norm_key.weight | [8192] | F32 | 32,768 | grouped gamma [2048, 4] |
| ple_norm_query.weight | [8192] | F32 | 32,768 | grouped gamma [2048, 4] |
| ple_norm_conv.weight | [8192] | F32 | 32,768 | grouped gamma [2048, 4] |
| ple_conv1d.weight | [4, 8192] | F16 | 65,536 | depthwise dilated causal conv taps (loaded as [4, 1, 8192]) |

### 2.4 Block 40: the MTP (nextn) block

Block 40 is a **full QSA block** (`recurrent_layers[40]` = false,
`compress_ratios[40]` = 4) with its own 256 experts. It is loaded with the MTP flags
(`qwen4exp.cpp:322-334`).

It differs from a trunk QSA block in these ways:
- Its quant types are all **Q5_K**, except the norms and router (F32) and the
  indexer projections (BF16). Its experts are Q5_K for gate, up and down
  (720,896 B each, so 2,162,688 B per expert).
- It has no `token_embd` or `output` of its own. It borrows the trunk's
  (`qwen4exp.cpp:615-617`).
- It has these extra tensors:

| Name | Shape | Type | Bytes | Role |
| --- | --- | --- | --- | --- |
| nextn.eh_proj.weight | [4096, 2048] | Q5_K | 5,767,168 | [enorm(e) ; hnorm(h)_s] → stream s |
| nextn.enorm.weight | [2048] | F32 | 8,192 | RMSNorm gamma for the token embedding |
| nextn.hnorm.weight | [8192] | F32 | 32,768 | **one** RMSNorm over the whole 8192-wide trunk residual (`qwen4exp.cpp:329`) |
| nextn.hc_head_norm.weight | [8192] | F32 | 32,768 | MTP final mixer gamma |
| nextn.hc_head_down.weight | [8192, 256] | Q5_K | 1,441,792 | MTP final mixer down |
| nextn.hc_head_up.weight | [256, 8192] | Q5_K | 1,441,792 | MTP final mixer up |

Block-40 totals: 40,238,080 B of non-expert weights and 553,648,128 B of experts.

### 2.5 Totals

The trunk (blocks 0..39) is identical in type layout across same-kind blocks.

| Class | Bytes |
| --- | --- |
| Trunk routed experts (40 × 256) | 17,448,304,640 |
| MTP routed experts (1 × 256) | 553,648,128 |
| Trunk dense (everything read per token except lookups and routed experts, including `output.weight` and `output_hc_*`) | 2,113,450,496 |
| MTP dense | 40,238,080 |
| token_embd | 349,634,560 |
| per_layer_token_embd | 11,520,258,048 |
| **All tensors** | **32,025,533,952** |

Types that occur: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL.

## 3. Forward pass

The reference is `qwen4exp.cpp:460-588` (the trunk graph) and `:590-688` (MTP).

### 3.1 Top level, per token

```
input: token id t, position p
e      = dequant_row(token_embd, t)                      # [2048] f32 (llama-graph.cpp:3006, a get_rows; tok_scale = 1)
H[s]   = e for s = 0..3                                   # hc_init, qwen4exp.cpp:500
for il = 0..39:
    if il == 1:  H = PLE(H, il)                           # 3.3, before the attention mix (qwen4exp.cpp:514)
    (a, inj) = HC_MIX(H, hc_attn_norm, hc_attn_down_inject, hc_attn_up)    # 3.4
    y = GDN(a, il)  if is_recr(il)  else  QSA(a, il)       # 3.5 / 3.6
    H = HC_COMBINE(H, y, inj)                              # 3.4
    (a, inj) = HC_MIX(H, hc_ffn_norm, hc_ffn_down_inject, hc_ffn_up)
    y = MOE(a, il)                                          # 3.7
    H = HC_COMBINE(H, y, inj)
h_nextn = flatten(H)                                       # [8192]; MTP input (qwen4exp.cpp:566)
o       = HC_HEAD(H, output_hc_norm, output_hc_down, output_hc_up)   # [2048]; no inject; this IS the output norm
logits  = output · o                                       # [248320] f32; no softcap, no scaling
```

In prefill, llama.cpp computes logits only for the output rows. The last trunk layer
crops to those rows after its token mixer (`qwen4exp.cpp:535-543`). This changes
nothing numerically for the rows that are kept.

### 3.2 The engram row indices (host side)

`llm_graph_input_qwen4exp_ple::set_input`, `qwen4exp.cpp:1320-1391`.

```
n = 3 (ngram_size), G = 8 (heads_per_ngram), EOS = 248044 (ple.eos_token_id)
ctx[0] = t                                    (an image/embedding position uses 248056 instead)
cut = false
for s = 1, 2:                                 # predecessors, s positions back
    u = cut ? NULL : token at position p - s in this sequence (NULL if p - s < 0 or no cached cell)
    cut = cut or u is NULL or u < 0 or u == EOS
    ctx[s] = cut ? EOS : u
for ng = 2, 3:
    mixed = (uint64)ctx[0] * m[0]
    for j = 1 .. ng-1:  mixed ^= (uint64)ctx[j] * m[j]       # wrapping 64-bit multiply, XOR
    for g = 0..7:
        h = (ng-2)*8 + g                                       # heads 0..7 bigram, 8..15 trigram
        row[h] = (int32)(mixed % vocab_size[h] + offset[h])
```

- `m` is `ple.layer_multipliers`, `offset` is `ple.head_offsets`, `vocab_size` is
  `ple.head_vocab_sizes`.
- 16 rows are read per token, each 128 values. Reads are in IQ4_NL: 16 × 72 B =
  1,152 B per token.
- The token's own EOS does not cut its own context. A predecessor equal to EOS cuts
  that slot and everything older.
- The reset token is `<|endoftext|>` (248044), **not** the chat turn end
  `<|im_end|>` (248046). So the window carries across chat turns.
- The predecessors come from the attention KV cells (`get_prev_tokens`), which
  include the current ubatch. A token shared by several sequences is rejected with
  an assert (`qwen4exp.cpp:1345-1348`).

**Gathering the vector** (`build_inp_ple`, `qwen4exp.cpp:1428-1449`):
`E = concat_h dequant(per_layer_token_embd, row[h])`, an F32 vector of
[16 × 128] = 2048 values. The layout is head-major, `E[h·128 + d]`.

### 3.3 PLE injection at block 1

`build_ple`, `qwen4exp.cpp:1451-1523`. Here `Hn_w(X)[s] = rmsnorm(X[s]) ⊙ w[s]`
means a per-stream RMSNorm over 2048, with gamma `w` viewed as [2048, 4].

```
key   = ple_key · E            # [8192] -> view [2048, 4]     (BF16 weight)
value = ple_value · E          # [2048]                        (BF16 weight)
K = Hn_{ple_norm_key}(key)
Q = Hn_{ple_norm_query}(H)                         # H = current residual (before block 1)
for s in 0..3:
    sc[s] = (Σ_i K[s][i]·Q[s][i]) / sqrt(2048)
    gate[s] = sigmoid( sgn(sc[s]) * sqrt( max(|sc[s]|, 1e-6) ) )
G[s] = value ⊙ gate[s]                             # [2048, 4]
N = Hn_{ple_norm_conv}(G)                          # flattened [8192] = channel c = s*2048 + i
# depthwise causal conv, kernel K = 4, dilation D = 3, history 9 tokens per channel (F32 state row p_l):
C[c] at position p = Σ_{k=0..3} w[c][k] * N[c] at position (p - (3-k)*3)     # w = ple_conv1d (F16), w[c][3] hits the current token
                                                   # missing history (p - ... < 0 at sequence start) = 0 (zero-initialised state)
H_out = H + G + silu(C)                            # all [2048, 4]
```

The conv history is per sequence and lives in the recurrent cache row `p_l`. It
holds the last 9 `N` vectors, which is 73,728 floats (`llama-hparams.cpp:288-295`).
It is written back after every ubatch, so a chunked prefill equals a single-shot
prefill (`qwen4exp.cpp:1494`, `:1393-1426`).

The conv is computed as im2col with dilation 3 followed by a mul_mat with the F16
taps (`qwen4exp.cpp:1513-1516`).

**OPEN:** we assume the state starts at zero for a new sequence, which is how
llama.cpp clears recurrent cells; see section 8.

### 3.4 Hyper-connection mixer and combine (the "gated residual with 4 branches")

`build_hc_mix`, `qwen4exp.cpp:360-428`; `build_hc_combine`, `:430-458`.

```
HC_MIX(H, g, W_di, W_up):                 # g [8192] F32, W_di [8192, 260], W_up [256, 8192]
    for s: n[s] = rmsnorm(H[s]) ⊙ g[s]    # grouped RMSNorm: reduce over 2048 per stream; g viewed [2048, 4]
    xn = flatten(n)                        # [8192], index s*2048 + i
    z  = (W_di · xn) * (1/4)               # [260]; scaled BEFORE the split (1/hc)
    lo = silu(z[0:256]);  inj = z[256:260]
    gate = W_up · lo                       # [8192] viewed [2048, 4]: a gate PER ELEMENT, not per stream
    a[i] = (1/4) * Σ_{s=0..3} n[s][i] * sigmoid(gate[s][i])        # [2048]
    return (a, inj)

HC_COMBINE(H, y, inj):                     # y [2048] = block output
    H[s] = H[s] + 2*sigmoid(inj[s]) * y    # for s = 0..3; 2*sigmoid centres the weight on 1

HC_HEAD(H, g, W_down [8192,256], W_up [256,8192]):      # final mixer, also the MTP head mixer
    same as HC_MIX, with z = (W_down · xn) * (1/4) [256], lo = silu(z), no inject
```

- The fused ops `ggml_dsv4_hc_pre_gated` and `ggml_dsv4_hc_post` are on by default
  (`src/llama-context.cpp:351-353`). They compute the same sum, in stream order
  s = 0..3 (`ggml-cpu/ops.cpp:11820-11838`).
- There is **no** layer norm anywhere else in the trunk. The `hc_*_norm` gammas are
  the only pre-norms.

### 3.5 Gated DeltaNet block (30 blocks)

`build_layer_attn_linear`, `qwen4exp.cpp:1104-1234`. Let `T` be the number of tokens
in the ubatch, all of one sequence.

```
qkvz  = attn_qkv_gate · a          # [12288]; qkv = [0:8192), z = [8192:12288)
ba    = ssm_beta_alpha · a         # [64];   beta_raw = ba[0:32], alpha = ba[32:64]
beta  = sigmoid(beta_raw)          # [32]
g     = softplus(alpha + ssm_dt) * ssm_a          # [32]; ssm_a = -exp(A_log) < 0, so g <= 0 (log decay)

# causal depthwise conv, kernel 4, stride 1, over the 8192 qkv channels (ggml_ssm_conv, ggml-cpu/ops.cpp:10164)
X[c] = [cs[c][0], cs[c][1], cs[c][2], qkv_0[c], ..., qkv_{T-1}[c]]   # cs = conv state: last 3 inputs, oldest first, F32
u_t[c] = Σ_{k=0..3} conv1d[c][k] * X[c][t+k]      # conv1d[c][3] multiplies the current token; plain f32 sum in k order
cs[c] <- last 3 columns of X[c]
u = silu(u)
q_h = u[128h : 128h+128]                 h = 0..15
k_h = u[2048 + 128h : …]                 h = 0..15
v_j = u[4096 + 128j : …]                 j = 0..31
q_h = q_h / sqrt(Σ q_h² + eps)           # L2 norm: build_gdn_l2_norm = rms_norm(x, eps/128) * (1/sqrt(128)) (models.h:14-18)
k_h = k_h / sqrt(Σ k_h² + eps)

# recurrence per V head j, using QK head kh = j mod 16 (iq1 = iv1 % neq1, ggml-cpu/ops.cpp:11454-11455)
# S_j is 128x128, S_j[i][c] with i over the key dim, c over the value dim. Stored transposed: M[c*128 + i] = S[i][c].
for each token t in order:
    S_j = exp(g_j) * S_j
    d[c]   = beta_j * ( v_j[c] - Σ_i S_j[i][c] * k_kh[i] )
    S_j[i][c] += k_kh[i] * d[c]
    o_j[c] = ( Σ_i S_j[i][c] * q_kh[i] ) / sqrt(128)           # the 1/sqrt(S_v) scale is on the output
o_j = rmsnorm(o_j) ⊙ ssm_norm ⊙ sigmoid(z_j)        # z_j = z[128j : 128j+128]; SIGMOID gate (Qwen3.5 used silu; qwen4exp.cpp:728)
y = ssm_out · concat_j o_j                             # [4096] -> [2048]
```

The exact op is `ggml_gated_delta_net_ext`, CPU code `ggml-cpu/ops.cpp:11377-11578`.
Its order of operations is: decay, then delta from the decayed state, then the
rank-1 update, then the output read from the updated state.

**State per sequence and layer** (`llama-hparams.cpp:208-249`, `:251-283`):
- S: `[128, 128, 32]` F32 = `n_embd_s` = 524,288 floats (2,097,152 B).
- Conv state: `(4−1) × 8192` F32 = 24,576 floats (98,304 B).
- Both types are fixed at F32 (`src/llama-model.cpp`, memory creation:
  `recurrent_type_r/s = GGML_TYPE_F32`).
- Over the 30 layers: 65,863,680 B. With the PLE conv row added (294,912 B), the
  total is 66,158,592 B = 63.09 MiB per sequence.

**Prefill form in llama.cpp.**
- **The CPU op is the same token-by-token recurrence for any T.** There is no chunked
  (WY / UT-transform) formulation in the graph.
- The HIP backend has a chunked kernel, `gated-delta-net-mma.cu`: chunks of C = 16
  tokens, an F32 state, and matmul operands split into BF16 hi + lo pairs.
- It is selected only for n_tokens ≥ 64 (on RDNA3.5 only for ≥ 2048) and only on
  RDNA3.5, CDNA, or Ampere/Ada/Blackwell NVIDIA (`gated-delta-net-mma.cu:437-476`).
- **On gfx1101 (RDNA3), llama.cpp's GDN prefill is the autoregressive kernel.**
  Our chunked kernel is therefore new work, and its parity reference is the
  sequential recurrence above.

**Rollback for speculative decoding.** `rs_replay` mode
(`src/llama-context.cpp:194-199`, `delta-net-base.cpp:200-285`):
- It keeps the committed state plus the per-token inputs (k, v, g, beta) of the
  last ubatch.
- The next call replays the accepted prefix (`n_rep`) before the new tokens.
- Without replay, llama.cpp asserts `n_rs_seq == 0`.

### 3.6 Qwen Sparse Attention block (10 blocks, plus MTP block 40)

`build_layer_attn`, `qwen4exp.cpp:1027-1102`; `build_qsa_sel`, `:828-965`;
k-pool bookkeeping, `src/llama-memory-hybrid-idx.cpp:391-480` and `:753-1005`.

#### 3.6.1 Projections

```
Qf = attn_q · a                       # [8192] = 16 heads × [q (256) | gate (256)], interleaved per head
q_h    = Qf[512h       : 512h+256]    h = 0..15
gate_h = Qf[512h + 256 : 512h+512]
q_h = rmsnorm(q_h) ⊙ attn_q_norm      # per head over 256
k   = attn_k · a  -> k_g, g = 0..1 (256 each);  k_g = rmsnorm(k_g) ⊙ attn_k_norm
v   = attn_v · a  -> v_g, g = 0..1 (no norm)
q_h = RoPE(q_h, p);  k_g = RoPE(k_g, p)        # 3.6.4
store k_g, v_g in the KV cache (F16 by default)
```

#### 3.6.2 Indexer and block selection

The indexer reads the same input `a` as q/k/v.

```
kraw = indexer.k_proj · a                     # [128], NO norm, NO rope
store kraw into the indexer cache row of this token's cell: row = [kraw (128) | pooled slot (128)], F16 by default
# a block (pool) b is the 4 consecutive tokens of ranks 4b..4b+3 in sequence order
if this ubatch completes block b (its rank-(4b+3) member is now cached):
    m  = (1/4) Σ_{k=0..3} kraw(member k)       # read back from the F16 cache; summed in member order
    kp = rmsnorm(m) ⊙ indexer.k_norm
    kp = RoPE(kp, position of the block's FIRST member)       # npos, llama-memory-hybrid-idx.cpp:892-899
    store kp (F16) in the pooled slot of the block's LAST member's row
qi = indexer.q_proj · a  -> 4 heads × 128;  qi_h = RoPE(rmsnorm(qi_h) ⊙ indexer.q_norm, p)
for each visible block b (b < floor((r+1)/4), i.e. all 4 members have rank <= r):
    score_b = Σ_{h=0..3} max(qi_h · kp_b, 0) * (1/sqrt(128))   # ggml_lightning_indexer, ggml-cpu/ops.cpp:12804-12873
non-visible / padded blocks get score -inf (pool_mask)
n_top = min(n_pool, 2048/4 = 512)     # n_pool = padded pool count = max(64, roundup64(n_pool_real + 1))
B = top n_top blocks by score, descending; ties -> LOWER block index (ggml-cpu/ops.cpp:8930-8936); -inf picks are dropped
tail = the (r+1) mod 4 most recent tokens (ranks r, r-1, ..., r-tail+1), i.e. the incomplete current block
attended cells = ∪_{b∈B} {4b..4b+3}  ∪  tail
```

Notes:
- **Block size is 4 tokens**, from `compress_ratios` = 4. The budget is 512 blocks
  = 2048 tokens plus a tail of up to 3, so at most 2051 cells.
- While a token sees ≤ 512 complete blocks (rank r ≤ 2050), every visible block is
  selected. QSA is then exactly dense causal attention.
- When the current token **completes** its block ((r+1) mod 4 = 0), the tail is
  empty and its own block is an ordinary candidate. Beyond 512 visible blocks, the
  token is **not guaranteed to attend to itself**. This follows from the code
  (`llama-memory-hybrid-idx.cpp:955` and `:980-982`) and was not checked against
  the HF reference; see section 8.
- The comment "the reference groups the visible tokens in cache order and always
  keeps the tail" sets `kpool_by_order = true` and `kpool_select_tail = true`
  (`qwen4exp.cpp:80-83`).
- Pools are formed per sequence from its first cell. The layout is append-only. An
  edit (`seq_rm`) re-pools from the edit position (`llama-memory-hybrid-idx.cpp:391-480`).
- The k-pool row layout is `indexer_kpool_row = 2`, i.e. raw key | pooled key
  (`qwen4exp.cpp:81`, `llama-memory-hybrid-idx.cpp:56`).
- The indexer cache type follows `type_k` (F16 by default).
- The indexer keys are cached **raw**. The K-shift path does not rotate them
  (`llama-memory-hybrid-idx.cpp:60`).
- `fused_top_k_mask` (default on, `src/llama-context.cpp:356-357`) builds the same
  additive mask with `ggml_top_k_mask` (`ggml-cpu/ops.cpp:11954`).
- The non-fused path builds it with `set_rows` (`qwen4exp.cpp:914-964`). Both keep
  the cells of live selected blocks plus the live tail cells. Everything else gets
  −inf.

#### 3.6.3 Attention over the selected cells

```
kq_scale = 1/16
for head h (GQA group g = h div 8):
    s_c = (q_h · K_c[g]) / 16      for c in attended cells
    o_h = Σ_c softmax(s)_c · V_c[g]
o_h = o_h ⊙ sigmoid(gate_h)
y = attn_output · concat_h o_h     # [4096] -> [2048]
```

- The selection mask replaces the causal mask (`build_attn_qsa`,
  `qwen4exp.cpp:967-1025`). The KV of this ubatch is written before it is read.
- If the KV cache is quantized, Q/K (and V) are multiplied by a Hadamard rotation
  before the cache and un-rotated on output (`qwen4exp.cpp:977-1023`,
  `src/llama-kv-cache.cpp:329-345`). With the default F16 cache there is no rotation.

#### 3.6.4 RoPE (IMRoPE)

- The rope type is `LLAMA_ROPE_TYPE_IMROPE` (`src/llama-model.cpp:4365`).
- `n_rot` = 64. Rotation is NeoX-style on dims [0, 64): pairs (i, i+32) for
  i = 0..31. Dims 64.. pass through unchanged (`ggml-cpu/ops.cpp:6594-6615`).
- Text tokens get the 4-component position [p, p, p, 0] (`src/llama-batch.cpp:205-215`).
- With sections [11, 11, 10, 0], all 32 frequency slots i use one of p_t, p_h, p_w,
  which are all p. Text RoPE is therefore exactly NeoX RoPE with angle
  `θ_i = p · base^(−2i/64)`, base = 1e7.
- Bit-exact detail: the angles are built iteratively in float32
  (`theta = p; theta *= powf(1e7, -2/64)` per pair; `ggml-cpu/ops.cpp:6374-6436`).
  `freq_scale` = 1, `ext_factor` = 0, and `mscale` = `attn_factor` = 1.
- `x'_i = x_i cos θ_i − x_{i+32} sin θ_i` and `x'_{i+32} = x_i sin θ_i + x_{i+32} cos θ_i`.
- The same `build_rope` call, with the same type, sections and 64 dims, rotates the
  indexer queries (128-dim heads) and the pooled indexer keys (`qwen4exp.cpp:871`,
  `:885`).
- Image tokens use a different (t, h, w) position. That only matters for vision
  (section 8).

#### 3.6.5 KV cache per QSA layer, per token (defaults)

| Cache | Content | Default type | Bytes per token |
| --- | --- | --- | --- |
| K | 2 heads × 256, after norm and RoPE | F16 (`common/common.h:367`) | 1,024 |
| V | 2 heads × 256 | F16 | 1,024 |
| Indexer | [raw key 128 \| pooled-key slot 128]; the slot is used only in each block's last row | follows `type_k`: F16 | 512 |

- Total: 2,560 B per token per QSA layer, which is 25,600 B per token over 10 layers.
- V is stored transposed when flash attention is off (`v_trans = !flash_attn`).
  `flash_attn` defaults to `AUTO`.
- The MTP block's KV lives in the separate draft context (3.9).

### 3.7 MoE block

`build_layer_ffn`, `qwen4exp.cpp:1236-1290`; `build_moe_ffn`, `src/llama-graph.cpp:2571-2970`.

```
l = ffn_gate_inp · a                 # [256], F32 weight
P = softmax(l)                       # over all 256 (gating = SOFTMAX)
E = argsort(P, desc)[0:8]            # ties -> lower expert id (cmp_argsort, ggml-cpu/ops.cpp:8857-8867); no groups, no bias
w_k = P[E_k] / max(Σ_k P[E_k], 6.103515625e-5)        # norm_w = true; clamp because expert_weights_norm_eps = 0
                                                       # no extra scale (expert_weights_scale = 0)
for k = 0..7:  y_k = down_{E_k} · ( silu(gate_{E_k} · a) ⊙ (up_{E_k} · a) )       # 2048 -> 512 -> 2048
moe = ((((y_0 w_0 + y_1 w_1) + y_2 w_2) + …) + y_7 w_7)                          # summed in selection order
sh  = ffn_down_shexp · ( silu(ffn_gate_shexp · a) ⊙ (ffn_up_shexp · a) )
sg  = sigmoid(ffn_gate_inp_shexp · a)                  # scalar; weight [2048]
y   = moe + sg · sh
```

The expert slice `E` of `ffn_*_exps` is the `ne2 = E` plane: bytes
`[E·per_expert, (E+1)·per_expert)` of the tensor.

### 3.8 Final norm, head, logits

`HC_HEAD` (3.4) is the only final normalization. `logits = output.weight · o`, with
248,320 outputs (`qwen4exp.cpp:576-587`). There is no soft-capping, no temperature
in the graph, and no logit scale.

### 3.9 The MTP block forward and llama.cpp's drafting

**Graph** (`graph_mtp`, `qwen4exp.cpp:590-688`). The inputs are the next token
`x_{p+1}` and `h` = `h_nextn` of the trunk at position p (8192 floats, the residual
before the final mixer).

```
hn = rmsnorm(h over all 8192) ⊙ nextn.hnorm   -> view [2048, 4]
en = rmsnorm(tok_embd[x_{p+1}]) ⊙ nextn.enorm  (one [2048] vector, used for all 4 streams)
H[s] = nextn.eh_proj · concat(en, hn[s])      # [4096] -> [2048], s = 0..3
QSA block 40 at position p+1 (HC_MIX attn, QSA with its own KV + indexer cache, HC_COMBINE,
                              HC_MIX ffn, MoE with block-40 experts, HC_COMBINE)
h_nextn' = flatten(H)                          # fed as h to the next draft step
o = HC_HEAD(H, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up)
logits = output · o                            # the TRUNK's output.weight (full 248,320 rows)
```

**Drafting** (`common/speculative.cpp:2192-2650`, type `draft-mtp`; selected with
`--spec-type draft-mtp`; context type `LLAMA_CONTEXT_TYPE_MTP`, `common/speculative.cpp:3572-3621`):
- The draft context holds only block 40's attention and indexer cache, and no
  recurrent state (`src/llama-model.cpp:3819-3835`).
- After every target batch, `process()` runs a catch-up decode on the draft
  context. Each target token `x_k` is paired with the target `h` of the previous
  position (`k−1`). The first token of a call takes `pending_h`, the last row of
  the previous call; it is **zero-initialised** for a new sequence
  (`speculative.cpp:2318`, `:2400-2440`).
- `draft()` starts from the last sampled token with `pending_h`. Each step decodes
  one token at position `pos0+i+1`. Its input h is the MTP's own `h_nextn` from the
  previous step (`speculative.cpp:2585-2643`).
- The draft sampler is top-k 10. By default it takes argmax (`p_min` = 0, greedy
  `cur_p->data[0]`). With `probabilistic` it samples instead.
- Defaults: `n_max` = 3 drafted tokens, `n_min` = 0, `p_min` = 0
  (`common/common.h:345-356`).
- The target verifies with `n_rs_seq > 0`. GDN rollback uses `rs_replay`
  (`common/common.h:421-430`, `src/llama-context.cpp:186-199`).
- **The fork supports MTP drafting for qwen4exp.** The code path exists end to end
  (the graph, memory filters and driver). It was not run (resource rule).

### 3.10 Prefill versus decode, and the batch semantics

- **Batch semantics:**
  - Every op is per token except GDN (sequential within the ubatch, 3.5), the
    PLE conv (causal, with history), and QSA (causal pool visibility per token by
    rank).
  - The KV, indexer rows and pooled keys of the ubatch are written before they are
    read in the same graph (`qwen4exp.cpp:857`, `:877`, `:1002-1003`).
  - llama.cpp splits a batch into ubatches (`n_ubatch`). Each ubatch only appends
    to the pool layout. Re-pooling `n_new` blocks per ubatch makes chunked and
    single-shot prefill equal (`llama-memory-hybrid-idx.cpp:637-737`).
- **Pool layout:** `kpool_by_order = true`, so pools are formed by **rank** in the
  sequence, not by position. For one text sequence from position 0 the two are the
  same.
- **Shapes of one decode step (T = 1):**
  - Residual [2048, 4].
  - GDN qkvz [12288], conv input [3+1, 8192], state [128, 128, 32].
  - QSA Qf [8192], k/v [512], indexer q [512], score [n_pool].
  - MoE logits [256], expert hidden [512] × 8.
  - Head [248320].
  - For prefill, add the token dimension T to every activation.

### 3.11 Precision and dtypes in llama.cpp's reference path

What the CPU backend does (`ggml-cpu`):
- **Activations are F32 between ops.** The residual H, the router probabilities and
  the logits are all F32.
- **Matmul with quantized weights.** The CPU quantizes the activation row to the
  weight type's `vec_dot_type` (`ggml-cpu/ggml-cpu.c:219-425`):
  - Q8_0 and IQ4_NL weights: activation to Q8_0. Per 32 values,
    `d = amax/127` stored as fp16, `q = roundf(x/d)` (`ggml-quants.c`,
    `quantize_row_q8_0_ref`).
  - Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_XXS and IQ2_XXS weights: activation to Q8_K. Per
    256 values, `iscale = −127/max` where `max` is the signed value of largest
    magnitude; `q = min(127, nearest_int(iscale·x))`; `d = 1/iscale` as F32; plus
    16-value block sums (`ggml-quants.c:2914-2950`).
  - BF16 weights (`ple_key`, `ple_value`, `indexer.q_proj`, `indexer.k_proj`):
    activation rounded to BF16, round-to-nearest-even (`ggml-impl.h:782-795`).
  - F16 weights (`ple_conv1d`): activation stays F32 (`vec_dot_type` F32 in this fork).
  - F32 weights (routers, shared-expert gate): F32×F32.
  - Dot products accumulate as integers within a block, then as F32 across blocks.
- **RMSNorm** sums `x·x` (float products) in **double** (`ggml_float`). Then
  `scale = 1/sqrtf((float)(sum/n) + eps)` and `y = x·scale·w`
  (`ggml-cpu/ops.cpp:4239-4290`).
- `ggml_vec_dot_f32` (used by GDN, the indexer and softmax) uses F32 SIMD
  accumulators. `ssm_conv` sums in F32 in tap order.
- **KV cache F16, indexer cache F16, GDN and conv states F32.**
  - Flash attention on CPU converts Q to the K cache's `vec_dot_type`, then runs an
    F32 online softmax (`ggml-cpu/ops.cpp:9115-9235`).
  - The pooled indexer key is built from raw keys **already rounded to F16**, and
    is itself stored as F16.
- **The engram rows** are dequantized from IQ4_NL to F32. They are then rounded to
  BF16 for `ple_key`/`ple_value` (CPU).
- The HIP backend (`ggml-cuda` compiled for HIP) takes other paths: MMVQ/MMQ with
  q8_1 activations, F16/BF16 tensor-core paths, and fused hc/top-k kernels. They
  were not traced here (section 8).

## 4. Quantization formats

Block layouts are from `ggml/src/ggml-common.h`; dequantization is from
`ggml/src/ggml-quants.c`. `fp16(x)` means IEEE half → float. Elements are produced
in index order `y[0..]`. All multi-byte fields are little-endian.

| Type | Elements/block | Bytes/block | Layout (in order) | Dequantization |
| --- | --- | --- | --- | --- |
| F32 | 1 | 4 | float | as is |
| F16 | 1 | 2 | IEEE binary16 | `ggml_compute_fp16_to_fp32` (`ggml-impl.h:451`) |
| BF16 | 1 | 2 | top 16 bits of an F32 | `f32 bits = bf16 << 16` (`ggml-impl.h:765`) |
| Q8_0 | 32 | 34 | `d` fp16; `qs` int8[32] | `y[j] = fp16(d)·qs[j]` (`ggml-quants.c:585-599`; struct `ggml-common.h:266-271`) |
| Q4_K | 256 | 144 | `d` fp16, `dmin` fp16, `scales` u8[12], `qs` u8[128] | see below (`ggml-quants.c:1585-1604`; `ggml-common.h:342-352`) |
| Q5_K | 256 | 176 | `d`, `dmin` fp16; `scales` u8[12]; `qh` u8[32]; `qs` u8[128] | see below (`ggml-quants.c:1787-1811`; `ggml-common.h:359-370`) |
| Q6_K | 256 | 210 | `ql` u8[128]; `qh` u8[64]; `scales` int8[16]; `d` fp16 | see below (`ggml-quants.c:1995-2023`; `ggml-common.h:377-382`) |
| IQ4_NL | 32 | 18 | `d` fp16; `qs` u8[16] | `y[j] = d·kv[qs[j] & 15]`, `y[j+16] = d·kv[qs[j] >> 4]`, j = 0..15 (`ggml-quants.c:2871-2887`; `ggml-common.h:500-504`) |
| IQ4_XS | 256 | 136 | `d` fp16; `scales_h` u16; `scales_l` u8[4]; `qs` u8[128] | see below (`ggml-quants.c:2889-2910`; `ggml-common.h:507-512`) |
| IQ3_XXS | 256 | 98 | `d` fp16; `qs` u8[96] = 64 grid-index bytes, then 8 × u32 scale-and-sign words | see below (`ggml-quants.c:2643-2669`; `ggml-common.h:422-425`) |
| IQ2_XXS | 256 | 66 | `d` fp16; `qs` u16[32] = 8 groups × 8 bytes | see below (`ggml-quants.c:2556-2579`; `ggml-common.h:396-399`) |

`kv` = `kvalues_iq4nl` = {−127, −104, −83, −65, −49, −35, −22, −10, 1, 13, 25, 38, 53, 69, 89, 113} (`ggml-common.h:1173-1175`).

**K-quant scale and min unpacking** (`get_scale_min_k4`, `ggml-quants.c:935-942`),
for j = 0..7:
- j < 4: `sc = scales[j] & 63`, `m = scales[j+4] & 63`.
- Otherwise: `sc = (scales[j+4] & 0xF) | ((scales[j−4] >> 6) << 4)` and
  `m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)`.

**Q4_K.** For chunk c = 0..3, 64 elements each, with `q = qs[32c .. 32c+31]`:
- `d1 = fp16(d)·sc(2c)`, `m1 = fp16(dmin)·m(2c)`; `d2` and `m2` the same with `2c+1`.
- `y[64c + l] = d1·(q[l] & 0xF) − m1` and `y[64c + 32 + l] = d2·(q[l] >> 4) − m2`,
  for l = 0..31.

**Q5_K.** Like Q4_K, plus a fifth bit. The low half of chunk c adds 16 if
`qh[l] & (1 << 2c)`; the high half adds 16 if `qh[l] & (1 << (2c+1))`. Here
`qh[l]` is indexed l = 0..31 for every chunk.

**Q6_K.** For each half n = 0, 1 (128 elements), with `ql` advanced by 64n, `qh` by
32n and `sc` by 8n, and for l = 0..31 with `is = l/16`:
- `q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) − 32` gives `y[128n + l] = d·sc[is+0]·q1`.
- `q2 = ((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) − 32` gives `y[128n + l + 32] = d·sc[is+2]·q2`.
- `q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) − 32` gives `y[128n + l + 64] = d·sc[is+4]·q3`.
- `q4 = ((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) − 32` gives `y[128n + l + 96] = d·sc[is+6]·q4`.

The float products are evaluated left to right: `d * sc * q`.

**IQ4_XS.** For sub-block ib = 0..7 (32 elements), with `q = qs[16·ib ..]`:
- `ls = ((scales_l[ib/2] >> 4·(ib%2)) & 0xF) | (((scales_h >> 2·ib) & 3) << 4)`
- `dl = fp16(d)·(ls − 32)`
- `y[32ib + j] = dl·kv[q[j] & 0xF]` and `y[32ib + 16 + j] = dl·kv[q[j] >> 4]`, for j = 0..15.

**IQ3_XXS.** For ib32 = 0..7:
- `aux = u32 at qs[64 + 4·ib32]`; `db = fp16(d)·(0.5 + (aux >> 28))·0.5`.
- For l = 0..3:
  - `signs = ksigns_iq2xs[(aux >> 7l) & 127]`.
  - `g1 = bytes of iq3xxs_grid[qs[8·ib32 + 2l]]` and
    `g2 = bytes of iq3xxs_grid[qs[8·ib32 + 2l + 1]]` (4 bytes each, little-endian
    byte order of the u32).
  - For j = 0..3: `y[32ib32 + 8l + j] = db·g1[j]·(signs & kmask[j] ? −1 : 1)` and
    `y[… + 4 + j] = db·g2[j]·(signs & kmask[j+4] ? −1 : 1)`.

**IQ2_XXS.** For ib32 = 0..7:
- `aux0, aux1 = two u32 at qs[4·ib32]` (byte offset 8·ib32 into the u16 array).
- `db = fp16(d)·(0.5 + (aux1 >> 28))·0.25`.
- For l = 0..3:
  - `grid = bytes of iq2xxs_grid[byte l of aux0]` (8 bytes of the u64).
  - `signs = ksigns_iq2xs[(aux1 >> 7l) & 127]`.
  - `y[32ib32 + 8l + j] = db·grid[j]·(signs & kmask[j] ? −1 : 1)`, for j = 0..7.

**Lookup tables to port with MIT attribution** (all in `ggml/src/ggml-common.h`):

| Table | Line | Type and size | Purpose |
| --- | --- | --- | --- |
| `kmask_iq2xs` | 562 | u8[8] | {1, 2, 4, …, 128} |
| `ksigns_iq2xs` | 566 | u8[128] | 7-bit sign index → 8-bit sign mask; bit 7 is the parity bit, so every mask has an even number of minus signs |
| `iq2xxs_grid` | 613 | u64[256] | each byte is one of {8, 25, 43} |
| `iq3xxs_grid` | 1070 | u32[256] | 4 magnitude bytes each |
| `kvalues_iq4nl` | 1173 | int8[16] | IQ4_NL / IQ4_XS levels |

`ksigns64` (`:577`) is a SIMD helper and is not needed for the reference.

**Activation quant type used by llama.cpp's CPU dot products:** Q8_K, with 256
values, a float `d`, int8 `qs[256]` and int16 `bsums[16]`, 292 B
(`ggml-common.h:386-390`).

The block sizes match the file: for example `ffn_gate_exps` =
2048·512·256/256 blocks × 136 B = 142,606,336 B.

## 5. Tokenizer and chat template

### 5.1 Model and pre-tokenizer

- **Model:** `tokenizer.ggml.model = gpt2`, so llama.cpp uses `llm_tokenizer_bpe`
  (`src/llama-vocab.cpp:3660`).
- **Pre-tokenizer:** `tokenizer.ggml.pre = qwen4` maps to
  `LLAMA_VOCAB_PRE_TYPE_QWEN35` with **`ignore_merges = true`** and
  `clean_spaces = false` (`src/llama-vocab.cpp:2616-2620`). The converter emits
  `qwen4` when the HF `tokenizer.json` has `model.ignore_merges`
  (`conversion/qwen4exp.py:73-81`).
- **Regex** (`src/llama-vocab.cpp:410-415`, one expression):
  ```
  (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
  ```
  It is a case-insensitive rewrite of the original
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
  Numbers split into single digits (`\p{N}`).
- **`ignore_merges`:** if a whole pre-token, after the byte-to-unicode mapping, is
  itself a vocab entry, it is emitted directly with no BPE merges
  (`src/llama-vocab.cpp:771`).
- **Special-token parsing:** control tokens in the input text are matched as
  specials when `parse_special` is true. The chat template path passes text that
  includes them.

### 5.2 Special tokens

There are 33 control tokens, ids 248044..248076:

| Id | Text | Id | Text |
| --- | --- | --- | --- |
| 248044 | `<|endoftext|>` (padding, PLE EOS) | 248061 | `<|fim_middle|>` |
| 248045 | `<|im_start|>` | 248062 | `<|fim_suffix|>` |
| 248046 | `<|im_end|>` (EOS) | 248063 | `<|fim_pad|>` |
| 248047 | `<|object_ref_start|>` | 248064 | `<|repo_name|>` |
| 248048 | `<|object_ref_end|>` | 248065 | `<|file_sep|>` |
| 248049 | `<|box_start|>` | 248066 | `<tool_response>` |
| 248050 | `<|box_end|>` | 248067 | `</tool_response>` |
| 248051 | `<|quad_start|>` | 248068 | `<think>` |
| 248052 | `<|quad_end|>` | 248069 | `</think>` |
| 248053 | `<|vision_start|>` | 248070 | `<|audio_start|>` |
| 248054 | `<|vision_end|>` | 248071 | `<|audio_end|>` |
| 248055 | `<|vision_pad|>` | 248072 | `<tts_pad>` |
| 248056 | `<|image_pad|>` | 248073 | `<tts_text_bos>` |
| 248057 | `<|video_pad|>` | 248074 | `<tts_text_eod>` |
| 248058 | `<tool_call>` | 248075 | `<tts_text_bos_single>` |
| 248059 | `</tool_call>` | 248076 | `<|audio_pad|>` |
| 248060 | `<|fim_prefix|>` | | |

- Ids 248077..248319 are 243 unused tokens (`[PAD248077]` … `[PAD248319]`, type 5).
  Ids 0..248043 are normal tokens.
- **BOS:** none is added (`add_bos_token` false), and the file has no BOS key.
- **EOS:** 248046 `<|im_end|>`.
- **End-of-generation set (llama.cpp):**
  - Built by token text (`src/llama-vocab.cpp:3296-3343`): `<|im_end|>` 248046 and
    `<|endoftext|>` 248044.
  - Plus the FIM tokens it detects: `<|fim_pad|>` 248063, `<|repo_name|>` 248064
    (FIM_REP) and `<|file_sep|>` 248065 (FIM_SEP).
  - **OPEN:** confirm this exact set from a llama.cpp load log once the machine is
    free.

### 5.3 How llama.cpp renders the chat

- llama.cpp renders the GGUF's Jinja template with its own Jinja engine
  (`common/chat.cpp:1240-1300`).
- It passes `messages`, `tools`, `add_generation_prompt`, `enable_thinking` (from
  `inputs.enable_thinking`), and `bos_token`/`eos_token`.
- If the request has `reasoning_effort`, it also sets `reasoning_effort` (and
  `reasoning_strength`) (`common/jinja/caps.cpp:31-35`).

### 5.4 What the template does

The template is the companion file `qwen4exp_chat_template.jinja`, 11,373 bytes.

**Thinking and effort.** The effort can be `xhigh`, `high`, `low` or `off`:
- `enable_thinking` unset (none): effort = `reasoning_effort` or **`high`**.
- `enable_thinking = true`: same, but `off` raises an error.
- `enable_thinking = false`: effort = `off`; any other explicit effort raises an error.

**The system block is always emitted first:**
`<|im_start|>system\nReasoning effort is set to {effort}.`
- If tools are given, it adds `\n\n# Tools …<tools>{json per line}</tools> …`
  followed by the XML tool-call instructions.
- The block ends with `<|im_end|>\n`.
- A user-supplied system or developer message is rendered as a **separate,
  additional** `<|im_start|>system\n…<|im_end|>\n` block.

**Messages:**
- `user`/`system`: `<|im_start|>{role}\n{content}<|im_end|>\n`.
- `assistant`:
  `<|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n`.
  - `reasoning` comes from `reasoning_content` or `reasoning`, trimmed.
  - `preserve_thinking` defaults to true. When it is false, reasoning is dropped
    before the last user turn.
  - Tool calls render as `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
- `tool`: `<|im_start|>tool\n{content}\n<|im_end|>\n`. Consecutive text-only tool
  results are reordered to match the order of their tool_call ids.
- Media parts become `<|vision_start|><|image_pad|><|vision_end|>` (video and audio
  have their own placeholders).

**Generation prompt:** `<|im_start|>assistant\n<think>`, plus `</think>` when
effort = `off`. So a non-thinking turn is prefilled with an empty think block.

**Precision note:** the template header says the reference encoder tokenizes message
text with `allow_special=false`. llama.cpp renders a flat string and re-tokenizes
it, so control-token text inside a user message becomes a control token. Exact-id
parity with the HF encoder therefore needs care (section 8).

## 6. Sampling defaults

- **From the GGUF:** `general.sampling.temp` = 1.0, `top_p` = 0.95 (stored as
  0.949999988079071), `top_k` = 20.
  - llama.cpp applies these as defaults unless the user overrides them
    (`common/common.cpp:1240-1251`).
  - So llama.cpp's default is the vendor **thinking** profile.
- **Not in the GGUF:** non-thinking T = 0.7, top_p = 0.8, top_k = 20, presence
  penalty 1.5. These are quoted in MASTER_PLAN §4.1 from the model card and were not
  re-checked in this task.
- `general.sampling.min_p`, the penalties and the `sequence` are absent, so the
  llama.cpp defaults apply.

## 7. Vision projector (low priority, header facts only)

`mmproj-BF16.gguf` (902,822,144 B, 334 tensors):
- `clip.projector_type = qwen3vl_merger`. The ViT is unmodified Qwen3-VL
  (`conversion/qwen4exp.py:288-291`).
- Hyperparameters:
  - 27 blocks, width 1152, FFN 4304, 16 heads.
  - Patch 16, image size 768, spatial merge 2.
  - `projection_dim` 2048, LayerNorm eps 1e-6, GELU.
  - Image mean and std both 0.5.
  - Deepstack all false.
- Weights are BF16, with F32 for biases, norms, the patch embedding (stored twice:
  `v.patch_embd.weight` and `.weight.1`) and `position_embd` [1152, 2304].
- Merger: `mm.0` [4608 → 4608] and `mm.2` [4608 → 2048].
- On the text side, an image position hashes `ple.image_token_id` 248056 for the
  engram lookup (3.2) and uses (t, h, w) IMRoPE positions.

## 8. Open questions

1. **Which llama.cpp backend is the parity reference** (CPU or HIP), and with which
   flags (flash attention on or off, `n_ubatch`)?
   - The CPU path's activation quantization (Q8_K / Q8_0 / BF16 rounding, 3.11) is
     exact and portable.
   - The HIP path's numerics (MMVQ q8_1, the MMQ tile order, the fused hc and top-k
     kernels, flash-attention tile softmax) were not traced.
   - Logit agreement between the two llama.cpp backends was not measured.
2. **QSA self-exclusion beyond 2050 tokens.** A token that completes its block can
   lose its own block in the top-512 selection (3.6.2). This is what the code does.
   Whether the HF reference behaves the same way cannot be checked: no HF modeling
   code is on this machine.
3. **PLE and GDN state at sequence start.** llama.cpp zero-initialises cleared
   recurrent cells (assumed from the general `llama_memory_recurrent` behaviour; not
   traced line by line for `p_l`). The MTP `pending_h` starts at zero
   (`speculative.cpp:2318`); whether that matches training is unknown.
4. **PLE reset token.** The hash resets only on 248044 `<|endoftext|>`. The
   converter takes the last element of the HF `eos_token_id` list. The HF config
   was not available to confirm the list.
5. **Tokenizer exactness.** `ignore_merges` plus the QWEN35 regex is what llama.cpp
   does. Equality with the HF tiktoken-style encoder on hard inputs (Unicode
   categories `\p{M}`, long digit runs, special-token text inside messages) must be
   tested in M1.
6. **End-of-generation set:** confirm 248044, 248046, 248063, 248064 and 248065
   from a llama.cpp load log.
7. **Default `enable_thinking` value** that llama.cpp's server/CLI passes when the
   user sets nothing: `inputs.enable_thinking` defaults were not traced. With
   `none`, the effort is `high`.
8. **The IQ3_XXS and IQ2_XXS files are not on this machine.** Their per-tensor type
   mix (which tensors are IQ3_XXS/IQ2_XXS, and what the dense tensors use) is
   unknown until their shard-1 headers are read.
9. **Expected byte-exactness of RoPE:** llama.cpp computes angles iteratively in
   float32 (3.6.4). The HIP kernel may use `powf` per index. Not checked.
10. **The HIP flash-attention kernel with the QSA selection mask** may or may not
    skip fully masked KV tiles. This affects llama.cpp's real bytes per token, not
    our spec.
