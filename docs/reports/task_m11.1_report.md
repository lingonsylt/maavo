# M11.1: vision path, specification and CPU reference

First step of M11 (vision input). It delivers an exact specification, a CPU reference of preprocessing and encoder, and a check of that reference against llama.cpp. There are no GPU kernels in this task and the engine and server are unchanged.

## 1. Result

- **The reference reproduces llama.cpp's encoder.** On nine test images the resized pixels are identical, bit for bit. With llama.cpp's own number formats imitated, the image tokens agree with a cosine of at least 0.999999863964 per image. The mean absolute error is at most 2.50710131e-05, for values whose RMS lies between 0.0483 and 0.0997.
- **llama.cpp's default CPU run is less exact than the reference.** It rounds activations to BF16 and F16. Against it, the F32 reference has a cosine of 0.999230345610 to 0.999982017890 per image, and the worst single token has 0.987236667471. llama.cpp differs from itself by a similar amount when flash attention is switched off (worst token 0.989803527981). A GPU version with 16-bit activations should be expected in that range, not in the range of the first point.
- **The vendor's code and llama.cpp differ in four places** (section 6). The one inside the encoder, the activation in the merger, changes the tokens by a mean of 0.000309 to 0.000326. On six of the nine images that is less than llama.cpp's rounding does.
- **On the GPU, vision can cost no VRAM while unused** and an estimated 24 to 43 ms for a 512 x 512 image (section 5, [ESTIMATE]).

Not done: the vendor's model was not run, no image was put through a text model, and no GPU work was measured.

## 2. What was added

| File | Content |
|---|---|
| `docs/spec/qwen4exp_vision.md` | Tensors, preprocessing, encoder math, merger, M-RoPE positions, engram input at image positions, token counts, with sources |
| `src/cpu/ref/vision.{h,cpp}` | The reference: size rule, resampler, normalisation, encoder, token positions, interleaved M-RoPE, comparison function |
| `src/tools/vision/main.cpp` | `maavo-vision`: `gen` (test images), `info` (size and token count), `encode`, `compare`. Input is PPM |
| `tests/test_vision.cpp` | 10 tests without a model file |
| `scripts/study/m11_1_mtmd/`, `m11_1_build_mtmd.sh` | A dump program for llama.cpp's encoder, built from a private copy of the source under `build/m11_1_mtmd/` |
| `scripts/study/m11_1_f32.py` | Widens the BF16 tensors of a GGUF to F32 (exact) |
| `scripts/study/m11_1_parity.sh` | The comparison below |
| `CMakeLists.txt` | The new source, tool and test |

`VisionEncoder::open` checks every key and shape and refuses a file with a tensor it does not use, so a different vision model fails loudly.

The size rule and the resampling method follow llama.cpp (MIT), whose resampler in turn follows Pillow. Both are named in the source. Nothing was taken from Seppia.

## 3. Unit tests

They cover the size rule and token counts (including halves, both limits and the vendor's limits), the resampler (hand-computed values, constant images, unchanged sizes), normalisation, patch order, position interpolation, both rotary embeddings, image token positions, and refusal of unknown files.

The encoder is checked on a small random model against a second implementation in the test, written from the formulas in double precision without the reference's code. The results agree within 2e-5 and do not depend on the thread count. With t = h = w, the M-RoPE function equals the text model's rotary embedding bit for bit.

The full CPU test suite passes on the final build: 6 of 6 ctest entries, 237 unit tests, 0 failures. The build has no warnings from the new files. No GPU test was built or run.

## 4. Parity with llama.cpp

**Setup.** llama.cpp build 13042 (68f578885), CPU backend, its own preprocessing and encoder code unchanged, called through its internal interface because the public one needs the text model's vocabulary. 4 threads. File: `mmproj-BF16.gguf`. The images come from `maavo-vision gen`.

**Pairings.**

| | Tested | Against | Shows |
|---|---|---|---|
| A | Reference, F32 | llama.cpp as it runs by default (flash attention on) | The difference a user of llama.cpp would see |
| B | Reference with llama.cpp's roundings | the same | How much of A is rounding |
| C | Reference, F32 | llama.cpp with weights widened to F32, flash attention off | Effect of the two roundings that remain there |
| D | Reference with those two roundings | the same as C | **Whether the implementation is right** |
| E | Reference with erf GELU in the merger | Reference with tanh | Size of the vendor difference |
| F | llama.cpp, flash attention off | llama.cpp, flash attention on | llama.cpp's own spread |

The roundings: pixels to F16 before the patch embedding, activations to BF16 before every BF16 matrix product, GELU through a 16-bit table, K and V to F16 with flash attention. Only the first and third remain with F32 weights and flash attention off.

**Pixels:** maximum error 0 on all nine images.

**Image tokens:**

**Pairing D, the implementation check**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.000237330794 | 1.49943776e-05 | 0.999999953817 | 0.999999765603 |
| strip_1000x50 | 62 | 0.00101913512 | 2.43243443e-05 | 0.999999911639 | 0.999999124253 |
| noise_333x517 | 160 | 0.000747829676 | 1.25058218e-05 | 0.999999914337 | 0.999999260302 |
| text_250x900 | 224 | 0.00144599006 | 2.50710131e-05 | 0.999999934992 | 0.999997992457 |
| text_800x300 | 225 | 0.000594064593 | 1.34009247e-05 | 0.999999941592 | 0.999999101915 |
| gradient_512x512 | 256 | 0.000449597836 | 1.20158199e-05 | 0.999999945506 | 0.999999006424 |
| gradient_640x427 | 260 | 0.000390410423 | 1.13893551e-05 | 0.999999935083 | 0.999999254405 |
| grid48_768x768 | 576 | 0.000767141581 | 1.53165207e-05 | 0.999999863964 | 0.999984155569 |
| large_2400x1600 | 2072 | 0.000450432301 | 8.01952273e-06 | 0.999999972298 | 0.999998734420 |

**Pairing A, against llama.cpp's default**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.0238134563 | 0.000811187243 | 0.999770873386 | 0.997933630076 |
| strip_1000x50 | 62 | 0.0352543294 | 0.00141806047 | 0.999696148112 | 0.997865318569 |
| noise_333x517 | 160 | 0.00527653843 | 0.000203139042 | 0.999982017890 | 0.999816610712 |
| text_250x900 | 224 | 0.0247701406 | 0.000704553377 | 0.999930525618 | 0.999091066483 |
| text_800x300 | 225 | 0.0111462995 | 0.000228855359 | 0.999978953197 | 0.999429377170 |
| gradient_512x512 | 256 | 0.0971198976 | 0.000934134385 | 0.999230345610 | 0.987236667471 |
| gradient_640x427 | 260 | 0.0674543381 | 0.000889881017 | 0.999398800773 | 0.990100115357 |
| grid48_768x768 | 576 | 0.0206362009 | 0.000360208013 | 0.999918246472 | 0.988750409076 |
| large_2400x1600 | 2072 | 0.0246466845 | 0.000176741634 | 0.999978649296 | 0.997049586580 |

**Pairing E, erf against tanh in the merger**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.00453457236 | 0.000321035847 | 0.999980195521 | 0.999895339578 |
| strip_1000x50 | 62 | 0.00458496809 | 0.000319294596 | 0.999987520935 | 0.999946712157 |
| noise_333x517 | 160 | 0.00458607078 | 0.000323408467 | 0.999970843060 | 0.999694430834 |
| text_250x900 | 224 | 0.00460112095 | 0.000308656307 | 0.999990933671 | 0.999646332111 |
| text_800x300 | 225 | 0.0046889782 | 0.000325192925 | 0.999975757457 | 0.999774573353 |
| gradient_512x512 | 256 | 0.00459489226 | 0.000322777321 | 0.999971108660 | 0.999611002275 |
| gradient_640x427 | 260 | 0.00460982323 | 0.000324656981 | 0.999962725203 | 0.999586964682 |
| grid48_768x768 | 576 | 0.00460553169 | 0.000322577237 | 0.999964469582 | 0.999553646712 |
| large_2400x1600 | 2072 | 0.00462687016 | 0.00032550146 | 0.999957331355 | 0.999668804943 |

**Pairing F, llama.cpp against itself**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.00922441483 | 0.000414539396 | 0.999954597774 | 0.999719320405 |
| strip_1000x50 | 62 | 0.0565823317 | 0.00149828649 | 0.999561551934 | 0.995345029289 |
| noise_333x517 | 160 | 0.00714468956 | 0.000230256717 | 0.999977402058 | 0.999530497367 |
| text_250x900 | 224 | 0.0337133259 | 0.000444078865 | 0.999975564871 | 0.998839738624 |
| text_800x300 | 225 | 0.0074313283 | 0.000236956979 | 0.999982820537 | 0.999751805322 |
| gradient_512x512 | 256 | 0.024313733 | 0.000402516684 | 0.999918755767 | 0.997469731800 |
| gradient_640x427 | 260 | 0.0166804194 | 0.000309353431 | 0.999941235360 | 0.998020430521 |
| grid48_768x768 | 576 | 0.0242067277 | 0.000293197918 | 0.999949932797 | 0.996083954124 |
| large_2400x1600 | 2072 | 0.0231162012 | 0.000186818249 | 0.999976072804 | 0.989803527981 |

**Pairing B**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.0109570026 | 0.000382832159 | 0.999951527538 | 0.999570169019 |
| strip_1000x50 | 62 | 0.0114061087 | 0.000644708921 | 0.999947256351 | 0.999487713068 |
| noise_333x517 | 160 | 0.0152144432 | 0.000232524994 | 0.999969977589 | 0.999517748492 |
| text_250x900 | 224 | 0.0211624503 | 0.000378271491 | 0.999984939781 | 0.999555559522 |
| text_800x300 | 225 | 0.0211711973 | 0.000237280289 | 0.999978870518 | 0.998944606704 |
| gradient_512x512 | 256 | 0.0176064223 | 0.000296479947 | 0.999953576686 | 0.999099445407 |
| gradient_640x427 | 260 | 0.0178373158 | 0.000223768138 | 0.999969276551 | 0.999354139509 |
| grid48_768x768 | 576 | 0.029633373 | 0.000279787318 | 0.999951323869 | 0.997351413347 |
| large_2400x1600 | 2072 | 0.0270723775 | 0.000154289674 | 0.999987027778 | 0.995957540435 |

**Pairing C**

| Image | Tokens | Max abs | Mean abs | Cosine | Worst token cosine |
|---|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 0.00122612715 | 9.04581035e-05 | 0.999998275752 | 0.999988274889 |
| strip_1000x50 | 62 | 0.00118538737 | 4.34397537e-05 | 0.999999729713 | 0.999998586627 |
| noise_333x517 | 160 | 0.00236092508 | 2.66174594e-05 | 0.999999517671 | 0.999992354699 |
| text_250x900 | 224 | 0.00298220664 | 5.43041387e-05 | 0.999999636652 | 0.999985433348 |
| text_800x300 | 225 | 0.00129824877 | 1.93286242e-05 | 0.999999883705 | 0.999997164395 |
| gradient_512x512 | 256 | 0.0371394157 | 0.000393280054 | 0.999874863499 | 0.997666928983 |
| gradient_640x427 | 260 | 0.0679769665 | 0.000477168584 | 0.999740654888 | 0.991346356708 |
| grid48_768x768 | 576 | 0.00375565886 | 3.78593077e-05 | 0.999998986346 | 0.999954720148 |
| large_2400x1600 | 2072 | 0.00253488123 | 1.9100391e-05 | 0.999999704984 | 0.999837270711 |

- **D is the proof of the implementation.** On the 512 x 512 gradient, the patch embeddings are bit-identical and the outputs of the 27 blocks stay at a cosine above 0.99999993 (checked at blocks 0, 1, 5, 13, 20 and 26).
- **C against D:** the 16-bit GELU table and the F16 pixels alone move single tokens by up to the amounts in C (worst token 0.991346356708 on the 640 x 427 gradient). The encoder amplifies small errors in some tokens. That matters for judging a GPU version: compare it per image with A and F, and look at the worst token, not only the mean.
- The numbers are from different runs of the script (section 7). All comparisons use files on disk, so they do not depend on machine load.

## 5. Design of the GPU step

### 5.1 Memory

| Item | Size |
|---|---:|
| Weights as in the file | 902,802,368 B (861.0 MiB) |
| One block | 30,508,352 B (29.1 MiB) |
| Everything outside the blocks | 79,076,864 B (75.4 MiB) |

Working buffers, computed from the shapes:

| Buffer (type) | 256 tokens | 2,116 tokens | 16,384 tokens |
|---|---:|---:|---:|
| Hidden state (F32) | 4.5 MiB | 37.2 MiB | 288 MiB |
| q, k, v (F16) | 6.8 MiB | 55.8 MiB | 432 MiB |
| FFN intermediate (F16) | 8.4 MiB | 69.5 MiB | 538 MiB |
| Image tokens (F32) | 2.0 MiB | 16.5 MiB | 128 MiB |

**Proposal: run in the slots that the prefill already borrows, and stream the weights.** This follows decision D12.

1. The batched prefill borrows the top expert-cache slots for the length of a call (`ExpertCache::lend` / `unlend`). Its scratch at chunk 4096 was 904 MiB (`task_m6.3_report.md`), plus the expert staging area. The encoder runs before the prefill in the same way, with its own layout of that memory.
2. Keep two block buffers (58.2 MiB) and load one block while the other runs. At the measured 28.4 GB/s (plan section 3) all weights take 31.8 ms per image [ESTIMATE]. With several images in a request, each block should process all of them before the next is loaded.
3. For 2,116 tokens this needs roughly 58 + 180 MiB [ESTIMATE], well inside the borrowed memory. Nothing stays in VRAM afterwards, so a text-only session keeps every slot. `lend()` and `unlend()` cost time per request; that has to be measured.
4. On the host the file stays memory-mapped, with a pinned staging buffer of two blocks. It occupies page cache only while in use. The first image after a cold start reads 902.8 MB from NVMe: about 259 ms at the measured 3.49 GB/s [ESTIMATE].
5. As in the prefill, weights go from pinned memory into borrowed slots with a shader copy, not with DMA (project rule).

**Weight format.** Converting to F16 for the F16 matrix kernels is nearly exact: 186,817 of 441,741,312 BF16 weights change, by at most 2.98e-8 (largest weight 1.1875; measured on the file). `pf_gemm_bf16` exists already, so conversion may not be needed.

**Activations.** The hidden state grows to an RMS of 127.8 after block 26 on the 512 x 512 gradient. Keep it in F32 between blocks and use F16 only inside the products, after LayerNorm.

### 5.2 Work per image

Multiply-accumulates (MAC), with T tokens and N = 4T patches:

`27 * (N * 1152 * 13216 + 2 * N² * 1152) + N * 768 * 1152 + T * (4608² + 4608 * 2048)`

The two patch kernels are counted as one, summed at load time.

| Tokens | MAC | Share of attention scores and sums | At 42 TFLOP/s [ESTIMATE] | At 23 TFLOP/s [ESTIMATE] |
|---:|---:|---:|---:|---:|
| 256 (512 x 512) | 4.95e11 | 13 % | 24 ms | 43 ms |
| 576 (768 x 768) | 1.30e12 | 25 % | 62 ms | 113 ms |
| 2,116 (llama.cpp's maximum) | 8.01e12 | 56 % | 381 ms | 696 ms |
| 16,384 (vendor's maximum) | 2.95e14 | 91 % | 14.0 s | 25.6 s |

42 and 23 TFLOP/s are the rates the plan gives for the prefill's dense and expert matrix products. Whether the attention part reaches them is unknown. Weight transfer, borrowing the slots and the prefill of the image tokens themselves come on top. The attention part grows with the square of the image area, which argues for a limit near 2,116 tokens.

### 5.3 Kernels

Needed: patch embedding with positions, LayerNorm, q/k/v preparation with 2D RoPE, full attention, GELU, merger. The matrix products can use the prefill's GEMM kernels if they take a bias or a separate add. Full attention has no counterpart in the engine: QSA attention works on selected blocks. It should process queries in tiles so that the N x N scores are never stored.

Acceptance could be: per image, mean absolute error and worst-token cosine against the F32 reference no worse than pairing A on the same images.

### 5.4 Changes to `Engine::prefill`

**Rank and position separate.** Today the index of a token serves as its cache row, its RoPE position and its place in the history. With an image, only the RoPE position changes: nx * ny tokens use max(nx, ny) positions (spec section 7.3).

**Proposal: identify image tokens by negative ids.** The history stays one `int32` per rank. Image token i gets an id below -1 derived from a hash of the image's content and i. An image store on the host maps these ids to the 2,048 floats, the grid and the start.

- The prefix cache, checkpoints, parking and spill files compare and hash the history (`restore_plan`, `fnv`). They then tell images apart without changes to that logic. With the real id 248056 at every image position, two different images of the same size would count as the same prefix, and the cache would reuse the wrong state.
- Penalty counting already skips ids outside the vocabulary (`src/core/sampling.cpp:33`).
- -1 stays reserved: `ple_rows` reads it as "no token".

| Place | Change |
|---|---|
| `Engine::prefill`, `prefill_part` (`src/engine/engine.h`) | Accept the ids above together with the image store. The range check at `src/engine/prefill.cpp:1153` must accept known image ids only |
| `Prefiller::chunk`, `gather` (`prefill.cpp`, near 1020) | Copy the image row into the staging buffer instead of dequantizing `token_embd`. This is host code; the kernels do not change. The MTP input is taken from the same buffer |
| Engram rows (`ple_rows` calls in `prefill.cpp` and `engine.cpp`, prefetch included) | Map image ids to 248056 first, for the token and both predecessors. Otherwise `ple_rows` reads a negative id as the end of the context |
| `rope_lds` in `pf_qsa_prep`, `pf_qsa_pool` (`src/kernels/hip/prefill_ops.hip`) and its copies in `ops.hip`, `window_common.h`, `decode_persistent.hip` | Take (t, h, w) from a device table indexed by rank; pair i uses component i % 3. Pooled keys use the entry of rank `4 * block` |
| The table | 3 x int32 per rank, 1,576,128 B for 131,344 ranks. After an image, the host writes the shifted positions for the ranks that follow, so decode and draft passes need no extra argument |
| Re-evaluated tail (`Engine::prefill`, up to 63 tokens) | Works through the image store. The store must keep an image as long as a live or parked sequence contains it |
| `save_state`, park and spill images | Must carry the list of images (start rank, nx, ny) to rebuild the table. The file version changes |
| Cache rows, QSA selection, GDN, PLE convolution | None: they use the rank |

The text-only path pays one table read per rotation. D12 allows 1 %; that needs an A/B run. If it costs more, the kernels can be compiled in two variants.

### 5.5 Server

- `reject_media_part` (`src/server/api.cpp:255`) has to give way to image parts, and the renderer's single `<|image_pad|>` must be expanded to nx * ny ids.
- An image decoder (PNG, JPEG) is needed. The project has none; adding a dependency requires review.
- Fetching remote URLs has security consequences (requests into the local network). Accepting only inline data would avoid them.

## 6. Decisions and open points

For follow-up testing:

1. **Merger activation:** the vendor uses the exact GELU (erf), llama.cpp the tanh form. Pairing E gives the size. I suggest erf for the product, since it is what the model was published with, and tanh for parity runs.
2. **Pixel limits:** llama.cpp uses 8 to 2,116 tokens, the vendor 64 to 16,384. I suggest the vendor's minimum and llama.cpp's maximum. llama.cpp itself warns that grounding tasks need at least 1,024 tokens.
3. **Resampler:** Pillow's weights (llama.cpp, implemented) or torchvision's 16-bit weights (vendor). The effect was not measured. The order of the two passes matters too: llama.cpp always filters horizontally first, but the installed Pillow 13.0.0 filters vertically first for `text_250x900` (wider and shorter after resizing), which changes values by up to 22 of 255. The other eight images match Pillow exactly. The order torchvision uses was not checked. I suggest keeping llama.cpp's method until the vendor's preprocessing can be run.
4. **Aspect ratio:** the vendor refuses more than 200:1. llama.cpp's rule can exceed its own maximum for such strips. I suggest refusing.

Open:

5. **An apparent flaw in llama.cpp:** when an image is split over several micro-batches, the first two tokens of each later one look up the wrong engram predecessors. I read this in the code and did not run it. A text-model comparison with images should set `n_ubatch` at least to the image's token count.
6. The vendor's model was not run, so agreement with it rests on reading its code.
7. No text-model output with an image was compared. The positions and engram rules are specified and unit-tested, but not verified end to end.
8. Transparency, colour profiles, image rotation tags and video are not covered.

## 7. Reproduction

```
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=OFF
nice -n 19 ionice -c 3 cmake --build build/cpu -j4
build/cpu/maavo_tests vision_
scripts/study/m11_1_build_mtmd.sh
scripts/study/m11_1_parity.sh <mmproj-BF16.gguf> build/cpu
```

The nine images were run in two parts. The first (512, 640, 768 and pairings A to C of the 2400 x 1600 image) was stopped at 03:30 on 2026-12-22, because a queued speed test had started. The rest ran from 03:41 in one hold of `scripts/gpu_run.sh`. Logs: `bench/results/m11.1/parity_part1.txt`, `parity_part2.txt`, `parity_part3.txt` (not in git), with the array dumps next to them. The block-by-block check of pairing D was a separate manual run with `--taps`.

The reference needed 135.4 s for the 2072-token image with 4 threads and peaked at 2,145,700 kB of memory. These are not performance figures.

**Overlap with other work.** The first part started after `maavo-ab13` had ended and was still running (4 threads at nice 19) when `maavo-q1` started at 03:24:51. It was stopped by 03:30:39. It overlapped the queue's two GPU tests, `cache_prefill` and `prefill`, which both exited 0, and about the first 20 seconds of the M6.13 A/B run. The first arm there (round 0, `build_release`) logged a load of 4.42529296875. By the project's rule (load above 3) round 0 should not be counted. The second part held the GPU lock from 03:41:18 to 03:46:55, which may have delayed `maavo-q2`.
