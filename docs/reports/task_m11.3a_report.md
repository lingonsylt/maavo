# M11.3a: image input in the server, up to the backend interface

A chat request with images is checked, decoded, resized and turned into a prompt with the final token ids. The backend gets the prompt and the preprocessed images. The real engine does not run images yet (M11.3b).

## 1. Result

- **All three chat endpoints take images:** `/v1/chat/completions`, `/v1/messages` (also inside `tool_result`) and `/v1/messages/count_tokens`.
- **Text-only requests are unchanged.** 157 requests to the server built from aae66db and to the new one gave the same status, headers and bodies (ids and times left out). The 94 prompt hashes in the two logs are equal.
- **Decoder:** 18 PNG files are identical to the reference. JPEG differs from Pillow by at most 4 of 255.
- **Damaged files:** no report from AddressSanitizer or UBSan, with 8,000 mutated files in the test and 400,000 in one longer run.
- **CPU time for a 4032 x 3024 JPEG:** 55.347 ms to decode and 268.554 ms to resize (medians of 5).
- **Tests:** the complete CPU ctest passes (7 of 7).

**For follow-up testing: the current stb_image release has a bug, so the vendored file comes from its `dev` branch** (section 3).

Not done: no GPU run and no run with the real engine. The GPU build of `maavo-server` and `maavo_gpu_tests` was compiled only.

## 2. Files

| File | Content |
|---|---|
| `src/server/image_input.{h,cpp}` | Data URL, base64, format and size checks, EXIF orientation, transparency, `load_image` |
| `src/server/stb_image.{h,cpp}` | The only file that compiles stb_image, with a limit on each allocation |
| `src/core/image_ids.h` | `image_content_hash` and `image_token_id`, for the server and the engine |
| `src/core/tokenizer/chat_template.{h,cpp}` | The renderer reports where each image's placeholder is (`ImageSlot`) |
| `src/server/api.cpp` | Image parts of both APIs, `load_images`, `tokenize_chat`, timing fields |
| `src/server/backend.{h,cpp}`, `scheduler.h` | `PromptImage`, `GenOptions::images`, `supports_images()`, a new parameter of `apply_template` |
| `src/server/fake_backend.{h,cpp}`, `src/tools/server/main.cpp` | Image support behind `set_supports_images` and `--fake-images` |
| `src/tools/image/main.cpp` | `maavo-image`: decode a file, measure times |
| `third_party/stb/` | stb_image.h, licence, and a README with the source |
| `tests/test_server_images.cpp`, `tests/test_tokenizer.cpp` | 12 new tests `srv_img_*`, 1 new test with the real vocabulary |
| `tests/server_test_util.h`, `tests/test_server.cpp` | Helpers moved out of `test_server.cpp`, nothing else changed there |
| `tests/fixtures/images/` | Five small JPEG files and the script that made them |
| `scripts/study/m11_3a_compare.py` | Comparison with Pillow; also makes the files of the timing run |
| `cmake/maavo_server.cmake`, `docs/RUNBOOK_server.md` | The new files; section "Images" |

## 3. Decoder

stb_image, unmodified, from github.com/nothings/stb, commit `593e3c23f6853a141e304628fa5f71e13a781013` (2026-12-07, branch `dev`).

- `stb_image.h`: sha256 `ed86a8575c23654010e71cf169ed2102fb25756d02512e245969462f14aa5ed1`
- `LICENSE`: sha256 `eb36e45c704dd0b59730115523e089b051852625b4db0a6fe76c991900af20e7`

**Why not the release on `master`.** The newest commit there (`1da9ade`, v2.34) decodes progressive JPEG wrongly. It drops the last blocks of a scan. I stored 60 random images once as plain and once as progressive JPEG with the same coefficients, which must give the same pixels:

| Commit | Images that differ | Largest difference | Refused |
|---|---|---|---|
| `1da9ade` (`master`, v2.34) | 54 of 60 | 179 | 1 |
| `593e3c2` (`dev`, used) | 0 of 60 | 0 | 0 |

The bug came with `3f9200a` (2026-11-02) and was fixed on `dev` with `f602184`. The last commit before the bug (`9fb4c3e`) does not compile with our settings (PNG and JPEG only). The test `srv_img_progressive_jpeg_is_exact` guards against it: its two files decode to pictures that differ in 624 bytes with `1da9ade` and in none now. When a release contains the fix, the file can move to it.

Checks of our own, because stb_image does not do them or does them late:

- Width, height and aspect ratio are read from the header before the full decode.
- Each allocation is limited by the size in the header, so a small file cannot unpack to gigabytes. Memory is zeroed, so old memory content never becomes pixels.
- PNG: every chunk's checksum is verified. Apple's own PNG variant (CgBI) is refused.
- JPEG: the file must have an end marker and at most 100 scans.

## 4. How placeholders are matched to images

**Today,** the whole rendered chat text is tokenized with control strings active. A `<|image_pad|>` that a user types becomes id 248056, as in llama.cpp. That stays so.

**With images,** the placeholders are never searched for in the text:

1. While the renderer writes the placeholder of a real image part, it records the byte offset and the number of the image.
2. `tokenize_chat` cuts the text at these offsets, tokenizes the pieces, and inserts nx * ny negative ids at each cut.
3. A typed marker string is not in the list, so it stays text. It cannot be taken for an image or shift one.

The image number is its position in the request. Tool results that the template reorders therefore keep their own images. If the number of recorded places differs from the number of images, the request fails with 500.

A test with the real vocabulary checks that cutting there does not change the ids of the text around the images (10 texts).

**Ids.** `image_token_id(hash, i)` gives a value in [-2147483648, -2]. The hash covers the size and all values of the preprocessed image.

## 5. Contract for M11.3b

- `GenOptions::images` lists the images by ascending `first`. Token i of an image stands at `prompt[first + i]`, row by row.
- **Only this list says where images are.** Id 248056 in a prompt is typed text.
- **Look up an image's rows by position, never by id.** Two tokens of one image can have the same id.
- **A negative id outside the listed ranges must be an error.** `/v1/completions` accepts token ids, so a client can send one. The API passes it on as before; today `Prefiller::run` refuses it. `check_images` in `fake_backend.cpp` shows the full check.
- Before a backend returns true from `supports_images()`, it compares the values of its vision file with `image_preprocessing()`.
- `ConcurrentBackend` does not pass on `supports_images()` yet, so it refuses images. M11.3b has to add that and carry `images` through.
- For the engram hash, image ids count as 248056 (spec section 7.4).
- The hash is not cryptographic. It separates images, but someone could build two images with the same hash on purpose.
- One preprocessed image of 2,116 tokens holds 26,001,408 B of floats (2,116 x 32 x 32 x 3 x 4). It stays in memory while the request waits in the queue.

## 6. Behaviour worth knowing

- **Order:** images are decoded in the request's own thread before it queues. One image at a time is decoded in the whole server, which limits memory and leaves cores to a running generation. Between images the server checks whether the client has left.
- **Body limit:** stays at 256 MiB. One 50-megapixel RGB PNG that does not compress is about 150 MB, about 200 MB as base64.
- **Log:** the timing line gets seven numbers (count, bytes, pixels, tokens, wait, decode and resize time), only for requests with images. Image content, names and text are not logged.
- **CMYK JPEG** uses stb_image's simple conversion, without a colour profile.

## 7. Tests

| Run | Result |
|---|---|
| Complete CPU ctest | 7 of 7 passed; same list as aae66db, including `dashboard` |
| `maavo_tests` | 261 ran, 0 failed (aae66db: 248); only the 13 new tests are added |
| ASan and UBSan, `srv_img` and the real-vocabulary test | 13 ran, 0 failed, no report |
| Mutated files in that run | 8,000: 1,419 decoded, 6,581 refused |
| Longer mutation run, same build | 400,000: 72,374 decoded, 327,626 refused, no report |
| GPU build (`maavo-server`, `maavo_gpu_tests`) | compiles; not run |

Comparison with Pillow 13.0.0, 203 x 101 pixels. PNG: RGB, RGBA, grey, grey with alpha, bilevel, palette (3 kinds), each plain and interlaced, are identical. 16-bit RGB and grey are identical to the high byte of the known samples.

| JPEG | Largest difference | Mean difference |
|---|---|---|
| Quality 90, 4:2:0 | 3 | 0.11573916012290884 |
| The same, progressive | 3 | 0.11573916012290884 |
| Quality 90, 4:2:2 | 4 | 0.04023801394917817 |
| Quality 90, 4:4:4 | 2 | 0.009478287730250858 |
| Quality 50, 4:2:0 | 3 | 0.14336113414297094 |
| Grey | 1 | 0.0009754670048285616 |
| CMYK | 1 | 0.0015444894243118892 |
| EXIF orientation 1 to 8, each | 2 | not computed |

## 8. Times and memory

CPU, one thread, median of 5. Load average 1.99 before and after, MemAvailable 11,466,328 kB before. The test images are generated, not real photos. The resize time includes the normalisation and the hash.

| File | Bytes | Tokens | Decode | Resize |
|---|---|---|---|---|
| 1920 x 1080 PNG, like a photo | 3,731,597 | 2,040 | 26.981 ms | 10.193 ms |
| 1920 x 1080 PNG, like a screenshot | 85,448 | 2,040 | 3.087 ms | 10.027 ms |
| 4032 x 3024 JPEG | 2,070,757 | 2,067 | 55.347 ms | 268.554 ms |
| The same with EXIF orientation 6 | 2,070,793 | 2,067 | 62.412 ms | 268.901 ms |
| 512 x 512 PNG | 473,668 | 256 | 3.179 ms | 0.987 ms |

For large photos the resize takes most of the time. It is the unchanged reference code of M11.1.

Large files, one run each, 7071 x 7071 pixels in one flat colour:

| File | Decode | Peak memory of the process |
|---|---|---|
| JPEG | 187.505 ms | 329,324 kB |
| Progressive JPEG | 311.960 ms | 591,356 kB |
| PNG | 59.877 ms | 330,264 kB |
| Progressive JPEG with 100 scans | 1,867.539 ms | not measured |

The server's own peak was 622,712 kB, in a session that included one request with 16 images of 4032 x 3024.

## 9. Open points

- **Damage inside JPEG image data is not always found.** The format has no checksum, so such a file can decode to a wrong picture.
- **The request body stays in memory until the request ends.** The parsed JSON is freed after decoding.
- **A client that leaves while its request is queued** frees its images only when its turn comes. The queue already worked that way.
- **Images in Anthropic's `system`** are refused, and `/v1/completions` takes none.
- stb's README asks that AI agents open no issues or pull requests there. I reported nothing to that project.

To repeat: `scripts/study/m11_3a_compare.py build/maavo-image <new directory>`, then `build/maavo-image time 5 <directory>/time_*`. The raw output is in `bench/results/m11.3a/` (not in git).
