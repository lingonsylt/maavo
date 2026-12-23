# M11.3b: images through the engine and the server

2026-12-22. Base: main c491e25 (M12.1 merged). Target PC, UD-IQ4_XS unless "AD" (the abliterated AD-IQ4_XS file) is named. Vision file: `mmproj-BF16.gguf`. Logs: `bench/results/m11.3b/` (git-ignored, in the task's worktree).

## 1. Result

- **A chat request with images gets an answer about them**, with `--mmproj FILE`. Both offered model files work, UD and AD.
- **Positions are right.** The rotated keys of the engine agree with the F32 reference, and those of llama.cpp with the same reference. A control that ignores the image positions is clearly off (section 3).
- **Logits:** the distance to the reference is about what the engine's int8 rounding causes on the CPU alone, with and without images.
- **Speculation, park and spill change nothing:** 7 of 7 first answers equal without speculation, 7 of 7 follow-ups equal after park and after spill, for both files.
- **Not met: a follow-up in the same session equals a fresh session.** 3 of 7 texts are equal. This is not caused by images: on main, text only, it is 3 of 8 (section 4).
- **Text only is unchanged:** all 31 code objects of main are byte-identical, greedy output is identical, 188 slots with and without `--mmproj`; decode -0.029 % (95 % interval -0.079 to +0.021), prefill +0.023 % (-0.036 to +0.082).
- **Time to the first token, later images:** 245.90 ms (256 tokens), 352.63 ms (576), 925.70 ms (2,072).
- **Wrong answers:** 2 of 14 first answers, both about the same pair of signs: "9 TO 17" is read as "9:30 - 17" (UD) and "B4 17" (AD). UD reads it correctly alone and in the other order, and the F32 reference prefers the same wrong token. One of the 14 follow-ups is wrong as well (UD, a sum of two bars). See section 4.

## 2. Design

**Memory.** `EngineOptions::mmproj` opens the vision file at the start and checks everything an image will need (exec mode, kernels for this model file, row width, and `required_bytes(2116)` = 193,158,656 B against the borrowed memory); a miss refuses the start with a message. No device memory, kernel, stream or pinned buffer is created then. At the first image the encoder runs in the slots the prefill has borrowed, inside the same loan and before the first chunk. It writes there with shaders only.

**Rows.** The encoder's output goes to host memory, kept by image hash, latest use last, at most 64 MiB (`Engine::kImageRowBytes`). `Prefiller` takes the row of a position inside a known image from there, for the trunk and for the MTP input. Ids are only checked: a negative id outside an image, or another image's id inside one, is an error. The engram hash maps ids below -1 to 248056, for the token and its predecessors.

**Positions.** `src/core/image_span.h` holds the rule (`rope_position`), shared by the engine, the reference and the tests.

- Prefill: chunks of a sequence with images use two kernels of a separate object (`prefill_image.co`) that read (t, h, w) from a table per chunk.
- Decode and draft passes always start after the last image, so they need a constant shift only. The exception is the pooled key of the block in which the last image ends: it takes the position of that block's first member, an image token. Both travel as one 20-byte kernel argument (`PImagePos`). These kernels are separate objects too (`*_img`), compiled from the same source.
- Text sessions run the text objects. Images cost them one check of an empty list per pass.

**Model files.** The image objects exist for the kernels of UD-IQ4_XS and for the `*_var` and `decode_mtp_q8` kernels of AD. UD-IQ3_XXS is refused at the start. UD-IQ2_XXS uses the same objects as UD-IQ4_XS and was not run with images.

**State.** The list of images belongs to the sequence: rollback, checkpoint restore and the re-evaluated tail cut it, park and spill store it. The history holds ids derived from the image's content, so another image of the same size does not match. The spill format is now version 3; a version 2 file is refused by its version.

**Server.** `supports_images()` is true when the vision file is loaded and patch size, merge size, mean and deviation match `image_preprocessing()`; otherwise the server does not start. **`--concurrent` with `--mmproj` is refused at the start.** Cancelling works between images and between chunks. The timing line gets `pf_encode_ms`, `pf_images_encoded` and `pf_image_tokens_encoded`. No image content or text is logged.

**Refused, with a message:** `save_state` and the multi-session window (`ms_*`) for a sequence with images.

## 3. Proof against the reference and llama.cpp

KL is (F32 reference || engine) in nats. "Prefill" and "windows" say which path computed the position. "int8 CPU" is the reference with the engine's int8 rounding against itself in F32.

| Prompt | Tokens | Prefill: mean KL, top-1 | Windows: mean KL, top-1 | int8 CPU: mean KL, top-1 | First draft |
|---|---:|---|---|---|---|
| one_image (256) | 399 | 0.010200, 88/91 | 0.004404, 45/48 | 0.019846, 130/139 | 18/20 |
| two_images (140 + 117) | 411 | 0.045903, 58/61 | 0.017921, 46/48 | 0.040997, 101/109 | 20/20 |
| image_then_long_text (300) | 709 | - | 0.010190, 313/320 | 0.014533, 313/320 | 155/160 |
| sign_answer (140 + 117) | 329 | 0.027127, 1/1 | 0.031815, 28/30 | 0.066033, 28/31 | 12/12 |
| text_a | 474 | 0.000656, 112/112 | 0.001002, 48/48 | 0.006031, 158/160 | 19/20 |
| text_b (code) | 428 | 0.003056, 110/112 | 0.003744, 47/48 | 0.005686, 156/160 | 20/20 |
| text_c | 634 | 0.000087, 10/10 | 0.000429, 310/310 | 0.001884, 319/320 | 123/124 |
| chat_a (text, answer of one_image) | 426 | 0.063504, 109/112 | 0.013365, 47/48 | 0.090621, 144/160 | 20/20 |
| chat_b (text) | 218 | 0.051042, 99/112 | 0.009842, 46/48 | 0.090976, 143/160 | 19/20 |

- The image prompts lie between running text (text_a to c) and short chat answers without an image (chat_a, chat_b). The prompt decides more than the image does.
- **Logits alone would not show a mistake in the positions.** Ignoring them moves the reference by a mean KL of 0.029048, 0.055909, 0.012551 and 0.075087 on the four image prompts, about as much as int8 rounding. So the stored keys were compared as well.

Mean cosine of the rotated part of all attention keys of the trunk against the reference:

| Prompt | Engine: image / text after it / windows | llama.cpp: image / text after it | Control: image / text after it / windows |
|---|---|---|---|
| one_image | 0.98819 / 0.99861 / 0.99852 | 0.97177 / 0.99557 | 0.79897 / 0.83008 / 0.72871 |
| two_images | 0.99140 / 0.99614 / 0.99809 | 0.97543 / 0.99275 | 0.72737 / 0.82072 / 0.73935 |
| image_then_long_text | 0.99038 / 0.99853 / 0.99862 | 0.97598 / 0.99578 | 0.82006 / 0.89817 / 0.69482 |

- The pooled indexer keys agree at 0.997 or more with the engine (control 0.57 to 0.72) and at 0.993 or more with llama.cpp. The keys of the draft block: text after an image and windows 0.990 or more, image rows 0.965 to 0.979.
- Single image rows are far off (smallest cosine -0.11363). The reference with int8 rounding has them too (-0.33151 on one_image).
- **AD:** one_image 0.013676, 88/91 and 0.011042, 47/48; two_images 0.070573, 59/61 and 0.017666, 44/48; text_a 0.000768, 112/112 and 0.000331, 48/48; chat_a 0.047071, 105/112 and 0.004012, 44/48. Attention keys: image rows 0.98438 and 0.99366, control 0.79437 and 0.72968.
- **llama.cpp** (CPU, its own encoder, `n_ubatch` 2048, tanh merger) against the reference with llama.cpp's image rows: one_image 0.024418, 132/139; two_images 0.054587, 104/109; image_then_long_text 0.020504, 313/320; text_a 0.004708, 159/160; text_b 0.011727, 152/160; text_c 0.007108, 317/320; chat_a 0.176361, 145/160; chat_b 0.202840, 136/160.

## 4. Behaviour through the server

Port 18113, options of `scripts/serve.sh`, thinking off, greedy. Pictures from `scripts/study/m11_3b_images.py`.

| Question | Picture | UD | AD |
|---|---|---|---|
| Text of a sign | MAAVO / 7361 / HELLO, 576 tokens | right | right |
| Count, colour, place of shapes | 3 red circles above, 2 blue squares that touch, 1 green triangle, 256 | "1 square (it looks more like a rectangle)", rest right | the same |
| The same with a gap between the squares | 256 | right | right |
| Title and bars of a chart | Mon 3, Tue 7, Wed 5, Thu 9; 300 | right | right |
| The same chart, large | 2,072 | right | right |
| Two signs | OPEN / 9 TO 17 and GATE / B42, 140 + 117 | **"OPEN 9:30 - 17"**, "GATE B42" | **"OPEN B4 17"**, "GATE B4 2" |
| Difference of two pictures | the shapes, and the same upside down | right (cut at 200 tokens) | right (cut at 200 tokens) |

- The touching squares are a flaw of the drawing; the answer describes what is there.
- **The wrong sign (UD).** The F32 reference with the engine's image rows also prefers ":" after "9". llama.cpp prefers "-" there; "TO" is not among its first three either. With the signs in the other order, or the sign alone, UD reads "9 TO 17". So it is the model, not the engine. For AD this was not checked.
- Large chart, follow-up "Which two days together had 12 visitors?": UD answers "Monday and Wednesday", which is wrong (8). AD lists the right pairs. Not checked against the reference.
- **Follow-ups:** all reused the image without encoding it again. Reused / prompt tokens (UD): sign 632/657, shapes 478/508, count 489/517, chart 467/495, large chart 2,150/2,172, two signs 329/353, flipped 749/774.
- **Same session against a fresh one:** UD 3 of 7 equal, AD 2 of 7. The answers say the same in other words. The cause is known (M6.6c, M10.2): the earlier answer was computed by decode windows in one case and by the prefill in the other, and the rounding differs. Main's own build with 8 text conversations: 3 of 8 equal.
- **Park, spill:** each compared with the live session: 7 of 7 equal, both files. In the spill run 4 sessions came back from the file, 3 from RAM.
- **Refusals:** without `--mmproj`: 400 "content part type 'image_url' is not supported: this server has no vision/audio input (text only)"; text still works. `--concurrent 2 --mmproj`: "--mmproj does not work with --concurrent: the concurrent scheduler has no images. Leave one of them out". `--fake --mmproj` is refused too.

## 5. Text only

- All 31 code objects of main have the same SHA-256 in the same build directory (built from main, then from this tree).
- A/B, main against this build **with** `--mmproj`: starts A B B A A B in one lock hold, 16 prompts of 31 to 6,751 tokens, 200 tokens each. The repeats of a prompt are averaged first. Load 0.86 to 2.87.

| | Difference | 95 % interval |
|---|---:|---|
| Decode, all prompts | -0.029 % | -0.079 to +0.021 |
| Prefill, all prompts | +0.023 % | -0.036 to +0.082 |
| Decode, 8 long prompts | -0.043 % | -0.121 to +0.035 |
| Prefill, 8 long prompts | -0.004 % | -0.106 to +0.098 |

- Greedy output of all 96 runs: identical per prompt.
- 188 slots per layer in all six starts. VRAM after the start: 16,819,822,592 to 16,819,834,880 B on main, 16,819,826,688 to 16,819,834,880 B here.

## 6. Time

Encode and prefill in ms; the prefill contains the encoding. Desktop idle otherwise.

| Image tokens | Later images: encode | Prefill | First token | First image, file cached: encode, prefill | First image, file not cached: encode, prefill |
|---:|---:|---:|---:|---|---|
| 256 | 38.94 (5 runs) | 238.26 | 245.90 | 58.0 to 59.7, 298.2 to 299.6 | 270.4 to 288.1, 511.1 to 528.3 |
| 576 | 67.20 (6 runs) | 343.23 | 352.63 | 79.5 to 80.6, 380.9 to 382.5 | 276.1 to 279.7, 578.2 to 581.7 |
| 2,072 | 355.27 (6 runs) | 914.90 | 925.70 | 363.2 to 365.2, 943.5 to 944.7 | 382.7 to 383.7, 957.8 to 962.0 |

- Later images: means. First images: 3 server starts each, the vision file dropped from the page cache with `posix_fadvise` for the last column. The load at the end of that batch was 4.34; the third repeat does not differ from the first two.
- **The next text request** (33 tokens, 18 runs): first token after 84.63 ms (77.1 to 106.8), decode 157.17 tok/s (156.58 to 157.67). Three before the first image: 101.1, 110.8, 91.2 ms and 145.20, 157.31, 157.68 tok/s. The slots are 188 before and after.
- **VRAM:** the first image adds 62,967,808 to 62,976,000 B at 2,072 tokens and 115,564,544 to 115,580,928 B at the smaller sizes. A longer text prompt adds 52,367,360 to 52,375,552 B on main as well, so about 63 MB belong to images. They stay until the server stops.
- **Decode after an image** ran at 94.58 to 125.92 tok/s with speculation; those are short answers that are harder to draft. Without speculation the image kernels reach 102.36 to 103.20 tok/s and the text kernels 103.09 to 103.83 at a similar length (4 runs each after a warm-up, different texts, no paired test).

## 7. Tests

- New: ctest `gpu_images` (4 tests: session reuse, another image of the same size, park, spill, old spill version; pieces inside an image and cancelling between images; refusals; keys against the reference with a control) and the CPU test `vision_image_spans`.
- `ctest -N` lists 24 entries: the 23 of main and `gpu_images`.
- Full ctest on the final build, the lock taken per entry: 23 passed, `gpu_window` failed because this fresh worktree had no `bench/results/m2.3/expert_profile_iq4xs.bin` (git-ignored). With the file linked, it passed (58.91 s).

## 8. Limits and open points

- Images do not work with `--concurrent`, UD-IQ3_XXS, `save_state` and the multi-session window.
- One image cannot be cancelled halfway; encoding 2,072 tokens takes 354.3 to 383.7 ms.
- The image hash separates images; it does not withstand a collision made on purpose.
- AD was checked for parity and behaviour, not for speed.
- Two disturbances: from about 08:28:24 to 08:28:42 a build of this task overlapped the `m121_models.sh` (reported at once). One early GPU run failed because another agent's test ran without the lock; it was repeated.

## 9. How to repeat

```
nice -n 19 ionice -c 3 cmake --build build/gpu -j4
python3 scripts/study/m11_3b_images.py bench/results/m11.3b/img
scripts/gpu_run.sh scripts/study/m11_3b_parity.sh gpu build/gpu OUT MODEL MMPROJ PROFILE
scripts/study/m11_1_build_mtmd.sh
scripts/gpu_run.sh scripts/study/m11_3b_parity.sh llama build/gpu OUT MODEL MMPROJ
export MODEL=... MMPROJ=... PROFILE=bench/results/m2.3/expert_profile_iq4xs.bin
scripts/gpu_run.sh python3 scripts/study/m11_3b_server.py behaviour build/gpu bench/results/m11.3b/img OUT
scripts/gpu_run.sh python3 scripts/study/m11_3b_server.py control BUILD_OF_MAIN bench/results/m11.3b/img OUT
scripts/gpu_run.sh python3 scripts/study/m11_3b_server.py time build/gpu bench/results/m11.3b/img OUT
scripts/gpu_run.sh python3 scripts/study/m11_3b_server.py first build/gpu bench/results/m11.3b/img OUT
scripts/gpu_run.sh python3 scripts/study/m11_3b_server.py ab BUILD_OF_MAIN build/gpu OUT --mmproj-b
```

The images must exist before the parity script runs. `OUT` of a parity run holds about 1.6 GB.
