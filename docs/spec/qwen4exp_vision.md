# Vision input of Qwen4-35B-A3B (spec, task M11.1)

What happens between an RGB image and the text model, precise enough to write a GPU version and to check it. The CPU reference that follows this document is `src/cpu/ref/vision.{h,cpp}`.

## 0. Sources and notation

| Tag | Source |
|---|---|
| [FILE] | `mmproj-BF16.gguf`, 902,822,144 B, from `unsloth/Qwen4-35B-A3B-GGUF` (snapshot `85a51187`). Its header was read directly. Metadata keys are quoted |
| [L] | llama.cpp build 13042, commit 68f578885 (`ref/llama.cpp`, MIT). Paths are relative to it. `mtmd/` stands for `tools/mtmd/` |
| [HF] | The vendor's code, fetched 2026-12-22. `modeling` = transformers main `modeling_qwen4_moe.py` (sha256 `9ff17dd9…`), `vision_utils` = transformers main `vision_utils.py` (`bcecd5a9…`), `imgproc` = `image_processing_qwen2_vl.py` (`771d7556…`). From the model repository `Qwen/Qwen4-35B-A3B` (revision `c93e56b8`): `config.json` (`14f1a743…`), `preprocessor_config.json` (`87f21cf5…`), `processing_qwen4.py` (`8dc71255…`) |
| [M] | This repository |

- A **patch** is 16 x 16 pixels. An **image token** is one row of the encoder's output and covers 2 x 2 patches, so 32 x 32 pixels.
- Tensor shapes are in ggml order (first dimension contiguous). `[a, b]` as a matrix maps a inputs to b outputs.
- W, H: size of the resized image in pixels. `nx = W/32`, `ny = H/32`: the token grid.
- Where llama.cpp and the vendor differ, both are given. Section 8 lists those cases as decisions.

## 1. Overview

```
RGB8 image
  -> resize to multiples of 32, inside an area range                     (section 3)
  -> (u8/255 - 0.5) / 0.5
  -> 16 x 16 patches -> linear to 1152, + interpolated learned positions (section 4)
  -> 27 pre-norm transformer blocks, full attention, 2D RoPE             (section 5)
  -> LayerNorm, join 2 x 2 patches (4608), linear, GELU, linear          (section 6)
  -> nx * ny image tokens of 2048 floats
  -> take the place of the token embeddings of <|image_pad|>             (section 7)
```

The vision tower is an unmodified Qwen3-VL ViT without deepstack ([L] `conversion/qwen4exp.py:288-291`; [HF] `config.json` `vision_config.deepstack_visual_indexes = []`).

## 2. The file

### 2.1 Metadata [FILE]

| Key | Value |
|---|---|
| `general.architecture` | `clip` |
| `clip.projector_type` | `qwen3vl_merger` |
| `clip.has_vision_encoder` | true |
| `clip.vision.image_size` | 768 (only fixes the position table: 768/16 = 48 per side) |
| `clip.vision.patch_size` | 16 |
| `clip.vision.spatial_merge_size` | 2 |
| `clip.vision.embedding_length` | 1152 |
| `clip.vision.feed_forward_length` | 4304 |
| `clip.vision.block_count` | 27 |
| `clip.vision.attention.head_count` | 16 (head size 72) |
| `clip.vision.attention.layer_norm_epsilon` | 9.999999974752427e-07 |
| `clip.vision.projection_dim` | 2048 |
| `clip.vision.image_mean`, `image_std` | [0.5, 0.5, 0.5] both |
| `clip.use_gelu` | true |
| `clip.vision.is_deepstack_layers` | 27 x false |
| `general.file_type` | 32 |

The keys for minimum and maximum pixels are absent, so a reader falls back to its own limits (section 3.1). The rotary base is absent too (section 5.2).

### 2.2 Tensors [FILE]

334 tensors, 902,802,368 B of data, starting at file offset 19,776.

| Tensor | Shape | Type | Bytes each |
|---|---|---|---:|
| `v.patch_embd.weight` | [16, 16, 3, 1152] | F32 | 3,538,944 |
| `v.patch_embd.weight.1` | [16, 16, 3, 1152] | F32 | 3,538,944 |
| `v.patch_embd.bias` | [1152] | F32 | 4,608 |
| `v.position_embd.weight` | [1152, 2304] | F32 | 10,616,832 |
| `v.post_ln.weight`, `v.post_ln.bias` | [1152] | F32 | 4,608 |
| `mm.0.weight` | [4608, 4608] | BF16 | 42,467,328 |
| `mm.0.bias` | [4608] | F32 | 18,432 |
| `mm.2.weight` | [4608, 2048] | BF16 | 18,874,368 |
| `mm.2.bias` | [2048] | F32 | 8,192 |

Per block, `v.blk.N.` with N = 0..26:

| Tensor | Shape | Type | Bytes each |
|---|---|---|---:|
| `ln1.weight`, `ln1.bias`, `ln2.weight`, `ln2.bias` | [1152] | F32 | 4,608 |
| `attn_qkv.weight` | [1152, 3456] | BF16 | 7,962,624 |
| `attn_qkv.bias` | [3456] | F32 | 13,824 |
| `attn_out.weight` | [1152, 1152] | BF16 | 2,654,208 |
| `attn_out.bias` | [1152] | F32 | 4,608 |
| `ffn_up.weight` | [1152, 4304] | BF16 | 9,916,416 |
| `ffn_up.bias` | [4304] | F32 | 17,216 |
| `ffn_down.weight` | [4304, 1152] | BF16 | 9,916,416 |
| `ffn_down.bias` | [1152] | F32 | 4,608 |

That is 10 global tensors (one row above names two) plus 12 x 27. The two patch kernels are the two time slices of the vendor's Conv3D ([L] `conversion/qwen3vl.py:137-145`; [HF] `modeling:1794-1811`). There is no pre-norm, class token or deepstack tensor.

## 3. Preprocessing

### 3.1 Size of the resized image

llama.cpp, for a still image ([L] `mtmd/mtmd-image.cpp:123-160`, called from `:943-956` with alignment 32 and `round_half_even`; parameters `mtmd/mtmd-model.cpp:692-724`), in **float32**:

```
w' = max(32, 32 * round_half_even(w / 32)) ;  h' likewise
if   w' * h' > max_px:  b = sqrt(h * w / max_px) ;  w' = max(32, 32 * floor(w / b / 32)) ;  h' likewise
elif w' * h' < min_px:  b = sqrt(min_px / (h * w)) ; w' = 32 * ceil(w * b / 32) ;           h' likewise
```

The image is stretched to exactly w' x h' (no padding, `RESIZE_ALGO_BICUBIC`, `PAD_NONE`).

| Limit | llama.cpp default | Vendor |
|---|---|---|
| Minimum | 8 tokens = 8,192 px (`mtmd-model.cpp:708`) | 64 tokens = 65,536 px (`preprocessor_config.json` `size.shortest_edge`) |
| Maximum | 2,116 tokens = 2,166,784 px (`set_default_max_tokens(46*46)` right after `:708`; `mtmd-model.h:298`) | 16,384 tokens = 16,777,216 px (`size.longest_edge`) |

- llama.cpp logs a warning when the minimum is below 1,024 tokens: it says Qwen-VL models need that many for grounding tasks (`mtmd-model.cpp`, in the same case).
- The vendor's formula is the same in double precision ([HF] `imgproc:63-88`), except that it has no `max(32, …)` in the first line and refuses aspect ratios above 200. llama.cpp has no aspect limit, only a bound of 65,536 per side (`mtmd-image.cpp:473`).
- For very long strips the `max(32, …)` in the reduction keeps one side at 32 while the other is not reduced enough, so the area can end above the maximum. Example: 100000 x 1 gives 465472 x 32, which the resampler then refuses.
- Video frames use another rule (`mtmd-image.cpp:1013-1044`). Video is outside this document.

### 3.2 Resampling

llama.cpp follows Pillow's 8-bit bicubic resampler ([L] `mtmd/mtmd-image.cpp:201-505`, which names Pillow's `Resample.c` as its origin):

1. Per axis: `scale = in / out`, `fscale = max(scale, 1)`, `support = 2 * fscale`. The filter widens when reducing (antialiasing).
2. Output sample `o` has its centre at `c = (o + 0.5) * scale`. Its inputs are `lo = max(0, int(c - support + 0.5))` up to `min(in, int(c + support + 0.5))`, exclusive.
3. The weight of input i is `k((i - c + 0.5) / fscale)` with the cubic kernel, a = -0.5: `((a+2)x - (a+3))x² + 1` for |x| < 1, `(((x-5)x + 8)x - 4)a` for |x| < 2. The weights are divided by their sum, in double.
4. Weights become int32 with 22 fraction bits: add 0.5 away from zero, then truncate.
5. Each value is `clip8((sum(w * u8) + 2^21) >> 22)`.
6. The horizontal pass runs first and its result is rounded to 8 bits. An axis whose size does not change is skipped.

The installed Pillow 13.0.0 gives the same bytes on eight of the nine test images. On the ninth (250 x 900 to 256 x 896, wider and shorter) it filters vertically first, and values differ by up to 22 of 255. Filtering horizontally and then vertically in two Pillow calls gives llama.cpp's bytes again. So llama.cpp's fixed order does not always match Pillow's. Other Pillow versions were not tested.

The vendor's processor is the torchvision version of the image processor (`preprocessor_config.json` `image_processor_type`), whose 8-bit path uses int16 weights. llama.cpp implements that variant too (`RESIZE_ALGO_FLAG_TORCH`, `mtmd-image.cpp:210-226`) but does not select it for this projector. The effect on the pixels was not measured.

### 3.3 Normalisation

`x = (u8 / 255 - 0.5) / 0.5` per channel in float32 ([L] `mtmd/mtmd-impl.h:945-973`), channel order R, G, B.

## 4. Patch embedding and learned positions

**Order.** Patches are in merge-block order everywhere: blocks of 2 x 2 patches row by row, and inside a block row by row ([L] `mtmd/models/qwen3vl.cpp:20-31`, `mtmd/mtmd-subcontext.cpp:1596-1624`; [HF] `vision_utils:118-120`). So four consecutive rows belong to one image token.

**Embedding.** For a patch with pixels `p[c][y][x]`:

```
h[o] = sum_{c,y,x} W0[o][c][y][x] * p[c][y][x] + sum_{c,y,x} W1[o][c][y][x] * p[c][y][x] + bias[o]
```

W0 and W1 are `v.patch_embd.weight` and `.weight.1`. A still image feeds both time slices ([L] `mtmd/mtmd-graph.cpp:362-376`, bias `qwen3vl.cpp:34-37`). An implementation may add the two kernels once at load time; the results then differ only by rounding.

**Positions.** The table is 48 x 48 rows of 1152, row `y * 48 + x`. It is resampled to the patch grid (gw x gh) by bilinear interpolation with aligned corners ([L] `mtmd/mtmd-graph.cpp:82-102`, mode at `qwen3vl.cpp:40`, arithmetic `ggml/src/ggml-cpu/ops.cpp:8374-8378, 8455-8495`; [HF] `modeling:1977-1981`, `vision_utils:231-297`):

```
sx = (gw - 1) / 47 ;  fx = x / sx ;  x0 = floor(fx) ;  x1 = min(x0 + 1, 47) ;  dx = fx - x0        (y likewise)
pos = T[y0][x0](1-dx)(1-dy) + T[y0][x1] dx(1-dy) + T[y1][x0](1-dx)dy + T[y1][x1] dx dy
```

A 48 x 48 patch grid (768 x 768 pixels) uses the table unchanged. The result is added to h.

## 5. The 27 blocks

[L] `mtmd/models/qwen3vl.cpp:70-165`; [HF] `modeling:1927-1955`. `*` and `+` with a vector act per element.

```
a  = LN(h; ln1)
q, k, v = split(attn_qkv @ a + b)                    # 3 x 1152, each 16 heads x 72
q, k = rope2d(q), rope2d(k)                          # section 5.2
o  = softmax(q k^T / sqrt(72)) v                     # every patch sees every patch of the image, no mask
h  = h + (attn_out @ o + b)
f  = gelu_tanh(ffn_up @ LN(h; ln2) + b)
h  = h + (ffn_down @ f + b)
```

### 5.1 LayerNorm and GELU

- `LN(x) = (x - mean) / sqrt(var + eps) * weight + bias`, with var divided by n = 1152 ([L] `ggml/src/ggml-cpu/ops.cpp:4142-4200`).
- `gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) x (1 + 0.044715 x²)))` ([L] `ggml/src/ggml-cpu/vec.h`, `ggml_gelu_f32`; [HF] `config.json` `hidden_act = gelu_pytorch_tanh`).

### 5.2 2D rotary embedding

Base 10000. It is not in the file: llama.cpp has it as a constant ([L] `mtmd/models/qwen3vl.cpp:104-109`), and the vendor's `config.json` sets no `rope_parameters` for the vision tower, so the library default `default_theta = 10_000.0` applies ([HF] `modeling_rope_utils.py:777, 802`, transformers main, sha256 `5b3fbc51…`; formula `modeling:1724-1778`).

A head vector has 72 values and all of them rotate, as pairs (i, i + 36):

```
i =  0..17 : angle = y * 10000^(-2i/36)
i = 18..35 : angle = x * 10000^(-2(i-18)/36)
u[i]    = v[i] cos - v[i+36] sin
u[i+36] = v[i] sin + v[i+36] cos
```

(x, y) are patch coordinates in the resized image, from 0. llama.cpp passes positions (y, x, y, x) with four sections of 18, but only the first two are reached (`mtmd-subcontext.cpp:1596-1624`; `ops.cpp:6374-6436`). It builds the angles by repeated float32 multiplication.

## 6. Merger

```
z = LN(h; v.post_ln)                                 # per patch, width 1152
z = 4 consecutive rows joined -> 4608
e = mm.2 @ GELU(mm.0 @ z + b) + b                    # 4608 -> 4608 -> 2048
```

[L] `mtmd/models/qwen3vl.cpp:166-181`; [HF] `modeling:1814-1830`. The output is nx * ny rows of 2048 in row-major grid order.

**The activation differs.** llama.cpp uses the tanh form here as well (`FFN_GELU`, `qwen3vl.cpp`; `mtmd-graph.cpp:467`). The vendor's merger uses `nn.GELU()`, the exact form `0.5 x (1 + erf(x / sqrt 2))` (`modeling:1821`). The reference supports both; see section 8.

There are **no extra outputs**: no deepstack layer, so the width is 2048 and nothing is added to later text layers ([FILE] `is_deepstack_layers`; [L] `mtmd-model.cpp:5350-5352`).

## 7. Into the text model

### 7.1 Markers and token count

- The chat template writes `<|vision_start|><|image_pad|><|vision_end|>` for a content part of type `image` or `image_url` ([M] `docs/spec/qwen4exp_chat_template.jinja:24-25`, `src/core/tokenizer/chat_template.cpp:329`). There is no text such as "Picture 1:" and no newline around it.
- Ids: `<|vision_start|>` 248053, `<|vision_end|>` 248054, `<|image_pad|>` 248056, `<|video_pad|>` 248057 ([HF] `config.json`; [M] `docs/spec/qwen4exp_model.md`, token table).
- The one `<|image_pad|>` stands for nx * ny positions ([HF] `processing_qwen4.py:164-169`). llama.cpp puts the same markers around the embeddings (`mtmd/mtmd.cpp:1126-1132`).

`tokens = (W / 32) * (H / 32)` ([L] `mtmd/mtmd-model.cpp:4962`), plus the two markers.

Image tokens for some sizes, computed with `maavo-vision info`:

| Image (w x h) | llama.cpp limits: resized, tokens (nx x ny) | Vendor limits: resized, tokens (nx x ny) |
|---|---|---|
| 32 x 32 | 96 x 96, 9 (3 x 3) | 256 x 256, 64 (8 x 8) |
| 256 x 256 | 256 x 256, 64 (8 x 8) | same |
| 512 x 512 | 512 x 512, 256 (16 x 16) | same |
| 768 x 768 | 768 x 768, 576 (24 x 24) | same |
| 1024 x 768 | 1024 x 768, 768 (32 x 24) | same |
| 1280 x 720 | 1280 x 704, 880 (40 x 22) | same |
| 1920 x 1080 | 1920 x 1088, 2,040 (60 x 34) | same |
| 1170 x 2532 | 992 x 2144, 2,077 (31 x 67) | 1184 x 2528, 2,923 (37 x 79) |
| 3840 x 2160 | 1952 x 1088, 2,074 (61 x 34) | 3840 x 2176, 8,160 (120 x 68) |
| 4032 x 3024 | 1696 x 1248, 2,067 (53 x 39) | 4032 x 3008, 11,844 (126 x 94) |

The vendor column uses the reference's float32 formula with the vendor's limits.

### 7.2 Embedding

An image token's 2048 floats replace the `token_embd` row, unscaled ([HF] `modeling:2385-2392`; [L] `src/llama-graph.cpp:3006`). From there on they are treated like a token embedding: copied to the four hyper-connection streams ([HF] `modeling`, `hidden_states.repeat(1, 1, hc_count)` in the text model's `forward`). For MTP, llama.cpp uses the image embedding itself as the embedding of that position (`src/models/qwen4exp.cpp:620-624`).

### 7.3 Positions: rank and M-RoPE position are two things

**Rank** is the index of a token in the sequence. **Position** is the triple (t, h, w) that only the rotary embedding uses.

- Text token: t = h = w = p.
- Image token i of an image that starts at p0: `t = p0`, `h = p0 + i / nx`, `w = p0 + i % nx` ([L] `mtmd/mtmd.cpp:5239-5249`; [HF] `modeling:2074-2124`).
- The next text token has position `p0 + max(nx, ny)` ([L] `mtmd.cpp:5309-5312`; [HF] `modeling:2209`). An image therefore uses nx * ny ranks but only max(nx, ny) positions, and `position - rank` changes at every image.
- `<|vision_start|>` and `<|vision_end|>` are ordinary text tokens.

Rotary embedding of the text model on its first 64 dimensions, pairs (i, i + 32), `angle_i = P_i * 1e7^(-2i/64)`: P is t for i % 3 = 0, h for i % 3 = 1, w for i % 3 = 2, for i = 0..31 (interleaved sections 11, 11, 10: [HF] `modeling:1087-1097`, `config.json` `mrope_section`; [L] `ggml/src/ggml-cpu/ops.cpp:6410-6419`). With t = h = w this is the engine's current embedding, bit for bit (unit test `vision_text_positions_mrope`).

| Component | Uses |
|---|---|
| QSA queries, keys, indexer queries | the token's own (t, h, w) |
| QSA pooled keys | the (t, h, w) of the block's **first member** ([HF] `modeling:1369-1372`; [L] `src/llama-memory-hybrid-idx.cpp:886-893`) |
| QSA block membership, visibility, top-k budget, tail | rank ([HF] `modeling:1111-1168, 1204-1270`, cumulative token counts; [L] `src/llama-memory-hybrid-idx.cpp:372-480`) |
| GDN state and convolution, PLE convolution | rank (sequential) |
| Causality | rank: image tokens are decoded causally ([L] `mtmd.cpp:4816-4836`, default case) |

### 7.4 Engram (n-gram) input

- An image position is hashed with the id **248056**, `<|image_pad|>`: [FILE of the text model] `qwen4exp.ple.image_token_id`; [L] `src/models/qwen4exp.cpp:1323-1333`; [HF] `modeling:2367-2372` passes the original `input_ids`, in which every image position holds that id.
- The predecessors are the previous ids by rank ([HF] `modeling:823-846`). Inside an image from its third token on, all three ids are 248056, so those positions read the same 16 rows. The first two image tokens still see `<|vision_start|>` and the token before it; the two tokens after an image see image ids. End-of-sequence cuts the context as usual.
- **Difference in llama.cpp:** its predecessor lookup for embedding batches goes by position. When an image is split over several micro-batches (default `n_ubatch` 512), the first two tokens of each later micro-batch find `<|vision_start|>` and the token before it instead of image tokens (`src/llama-kv-cache.cpp:2335-2392`, `src/llama-kv-cells.h:399-411`; read from the code, not run). A comparison of text-model outputs should use `n_ubatch` at least as large as the image. The vendor's rule is the one above.

## 8. Decisions and open points

Decisions for the reviewer:

1. **Merger activation:** erf (vendor) or tanh (llama.cpp). The task report gives the size of the difference.
2. **Pixel limits:** llama.cpp's 8 to 2,116 tokens, the vendor's 64 to 16,384, or our own. The maximum fixes the encoder's scratch memory and its longest run.
3. **Resampler:** Pillow weights (llama.cpp) or torchvision's int16 weights (vendor), and the order of the two passes (section 3.2). The order torchvision uses was not checked.
4. **Aspect ratio:** refuse above 200 as the vendor does, or accept as llama.cpp does.

Open:

5. The vendor's model was not run. Everything marked [HF] was read from code.
6. How an image with transparency or a colour profile becomes RGB8 is not covered; both sources start from decoded RGB.
7. Video (two frames per time slice, its own size rule and timestamps) is not covered.
