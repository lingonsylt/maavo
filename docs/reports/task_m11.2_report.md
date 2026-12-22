# M11.2: vision encoder on the GPU, standalone

A preprocessed image goes in, the image tokens (T x 2048 floats) come out in host memory. The engine, the server and the text kernels are unchanged.

## 1. Result

- **Accuracy: all nine images pass.** For every image both the mean absolute error and the worst token are better than pairing A of the M11.1 report (section 3).
- **Time per image, model file in the page cache: 37.999 ms (256 tokens), 62.030 ms (576), 351.536 ms (2,072).** Medians of 7 runs. The first image of a process with the file not cached took 262.790 ms at 256 tokens.
- **Memory: a block of 77,004,800 B for 256 tokens and 193,158,656 B for 2,116 tokens**, given by the caller. Nothing else stays in VRAM apart from the code objects and streams.
- **Tests pass:** 6 CPU tests, 4 new GPU tests, and the GPU quick test (31 ran, 0 failed).

Not done: no image was put through the text model, the vendor's model was not run, and the encoder was not run beside a loaded engine.

## 2. Files

| File | Content |
|---|---|
| `src/engine/vision_gpu.{h,cpp}` | Class `VisionGpu`: `open`, `required_bytes(tokens)`, `encode(image, block, bytes)` |
| `src/kernels/hip/vision_ops.hip` | Its kernels, a code object of its own |
| `src/tools/vision/gpu_main.cpp` | `maavo-vision-gpu encode-gpu`: images in, time, phases, VRAM and comparison out. Built only with `MAAVO_GPU` |
| `src/tools/vision/files.h`, `main.cpp` | PPM and array helpers, moved out of `main.cpp` so that both tools use them |
| `src/cpu/ref/vision.{h,cpp}` | Product limits (64 to 2,116 tokens), the 200:1 aspect ratio check, and the position interpolation weights as a function of their own |
| `tests/test_gpu_vision.cpp`, `tests/test_vision.cpp` | 4 GPU tests (prefix `vision_gpu_`), 1 CPU test for the limits |
| `scripts/bench/m112_vision.sh` | Reference arrays, accuracy, time, cold file and memory runs |
| `CMakeLists.txt`, `cmake/maavo_gpu.cmake` | The new files, ctest `gpu_vision`, one vision test in `gpu_quick` |

After the change to `vision.cpp`, five of the nine reference arrays were computed again. All five are byte-identical to those of M11.1. The other four were not repeated.

How it works:

- The weights stay in the mapped file. Two host threads copy one block into pinned memory, and a shader copies it into one of two weight buffers while the GPU works on the other. BF16 becomes F16 in that shader.
- The hidden state is F32 between blocks. Inputs of the matrix products are F16.
- Attention works through the queries in tiles and never stores the N x N scores.
- The patch embedding uses the existing kernel `pf_sgemm_f32v`, unchanged. The other products needed a bias, GELU or rotation built in and have new kernels.
- `open` refuses what the kernels cannot run: head size other than 72, merge size other than 2, a width above 1152 or not a multiple of 64, mixed BF16 and F16.

## 3. Accuracy

Against the F32 CPU reference. The limits are pairing A of M11.1, which used the tanh merger, so the tanh columns are the acceptance test. The erf columns are the product setting against the erf reference.

| Image | Tokens | Mean abs. error, tanh | Limit | Worst cosine, tanh | Limit | Mean abs. error, erf | Worst cosine, erf |
|---|---:|---:|---:|---:|---:|---:|---:|
| tiny_40x30 | 12 | 8.40285442e-05 | 0.000811187243 | 0.999953164882 | 0.997933630076 | 8.39066376e-05 | 0.999953131367 |
| strip_1000x50 | 62 | 0.000188255579 | 0.00141806047 | 0.999940736951 | 0.997865318569 | 0.000188353887 | 0.999940867003 |
| noise_333x517 | 160 | 3.42907097e-05 | 0.000203139042 | 0.999995877565 | 0.999816610712 | 3.43932463e-05 | 0.999995856410 |
| text_250x900 | 224 | 0.000104153425 | 0.000704553377 | 0.999920755526 | 0.999091066483 | 0.000104122587 | 0.999920686418 |
| text_800x300 | 225 | 4.41501499e-05 | 0.000228855359 | 0.999968650826 | 0.999429377170 | 4.41343094e-05 | 0.999968527246 |
| gradient_512x512 | 256 | 8.27063363e-05 | 0.000934134385 | 0.999916901408 | 0.987236667471 | 8.26905446e-05 | 0.999917354519 |
| gradient_640x427 | 260 | 8.35237736e-05 | 0.000889881017 | 0.999818607020 | 0.990100115357 | 8.35693892e-05 | 0.999818750593 |
| grid48_768x768 | 576 | 5.5190784e-05 | 0.000360208013 | 0.999837943705 | 0.988750409076 | 5.51915653e-05 | 0.999836778313 |
| large_2400x1600 | 2072 | 3.03262507e-05 | 0.000176741634 | 0.999835831404 | 0.997049586580 | 3.03307765e-05 | 0.999834659263 |

`tiny` and `strip` are below the product minimum of 64 tokens. They were run with M11.1's minimum of 8, so that they match its arrays.

## 4. Memory

Used VRAM from sysfs, one process per size. The peak was polled about once per millisecond.

| Tokens | Block | Used before start | Used with the block | Peak while encoding | Peak minus start |
|---:|---:|---:|---:|---:|---:|
| 256 | 77,004,800 B | 320,937,984 B | 633,614,336 B | 633,622,528 B | 312,684,544 B |
| 2,116 | 193,158,656 B | 320,937,984 B | 751,058,944 B | 751,067,136 B | 430,129,152 B |

The part that is not the block is 235,679,744 B and 236,970,496 B: the HIP runtime of the process, code objects and streams. How much of it the encoder would add inside a running engine was not measured.

On the host the encoder keeps pinned memory while the object lives: two staging buffers of about one block of weights each (a block is 30,508,352 B in the file), and one buffer for the pixels and the output.

## 5. Time

`encode` only: preprocessing and `open` are not included. Medians of 7 runs after an untimed one, erf merger, all in one hold of the GPU lock. The one-minute load average was 1.90 to 1.99. The five-minute value was still 9.62 to 9.51 from earlier work.

| Tokens | Median | Lowest | Highest | M11.1 estimate |
|---:|---:|---:|---:|---:|
| 256 | 37.999 ms | 37.917 ms | 38.168 ms | 24 to 43 ms |
| 576 | 62.030 ms | 60.158 ms | 62.734 ms | 62 to 113 ms |
| 2,072 | 351.536 ms | 350.909 ms | 352.673 ms | 381 to 696 ms (for 2,116) |

At 2,116 tokens the memory run gave a median of 369.512 ms over 5 runs. The load average was not logged at that point, so it does not count as a timing result.

**First image of a process, 256 tokens.** Five processes each, alternating. The file was dropped from the page cache before every cold run and checked with `fincore` (0 B cached).

| Model file | Median | Lowest | Highest |
|---|---:|---:|---:|
| Not cached | 262.790 ms | 259.117 ms | 267.025 ms |
| Cached | 48.742 ms | 48.444 ms | 48.973 ms |

**GPU time per phase**, from a separate profiled run. The weight copy runs beside the other phases, so the columns do not add up to the time per image.

| Phase | 256 tokens | 576 | 2,072 |
|---|---:|---:|---:|
| Weight copy (own stream) | 35.648 ms | 32.753 ms | 34.120 ms |
| q, k, v with rotation | 4.997 ms | 10.695 ms | 38.640 ms |
| Attention | 3.879 ms | 16.056 ms | 205.060 ms |
| Attention output | 3.850 ms | 4.306 ms | 13.647 ms |
| FFN | 13.205 ms | 23.392 ms | 83.619 ms |
| Everything else | 1.885 ms | 3.118 ms | 10.294 ms |

- **Small images are limited by the weights, not by the GPU.** At 256 tokens the host spends 36.2 ms copying them out of the mapped file. A faster kernel would not help there.
- **Large images are limited by attention**, which reaches 41.7 TFLOP/s at 2,072 tokens (computed from the shapes).

Three findings from tuning, for later work. These were single exploratory runs, not paired ones.

- A weight copy with 64 workgroups slowed down the products beside it: about 59.3 ms per image at 256 tokens, against 43.6 ms with 6. It now uses 8.
- Branches for partial tiles made the compiler spill registers in the matrix kernels. Moving them to compile time cut the FFN from 123.6 to 84.3 ms at 2,072 tokens.
- Copying with stores that bypass the cache took the time at 256 tokens from 44.4 to 37.9 ms. More than two threads were slower.

## 6. Tests and text code objects

- CPU: `unit_tests`, `tokenizer_parity`, `chat_template_parity`, `schema_validation`, `server_api`, `sampling_cpu`: 6 of 6 passed.
- GPU: `gpu_vision` 4 ran, 0 failed. `gpu_quick` 31 ran, 0 failed. The other GPU tests were not run, because no code they use has changed.
- The GPU tests use a small random model and need no model file. They compare several grid shapes with the CPU reference, test sharp attention and an F16 file, check that nothing outside the block is written, and check the refusals.
- One of the new tests failed now and then while I was writing it (3 of 25 runs). The cause was in the test: it did not wait for its own memory fill. After the fix 120 of 120 runs passed.

**Text code objects: no kernel source or shared kernel header has changed, but the file hashes cannot show it.** The compiler puts a file id into every code object, and the id differs between checkouts. So `arm_hashes.py` reports different hashes for this worktree and for `build_m721` of the main checkout. I compared the contents instead (`bench/results/m11.2/co_sections.py`, result in `co_sections.txt`). In all 25 text code objects the machine code, the kernel descriptors and the metadata are identical. Only the id and the symbol and dynamic-link tables around it differ. Compiling with the main checkout's paths, in a private mount, did not give equal hashes either.

After merging, the text code objects in an existing build directory should not even be recompiled. Their hashes before and after the build then give the literal check.

## 7. Not done, and limits

- One image per call. Several images in a request each stream all weights again.
- A running `encode` cannot be cancelled. The longest one measured is about 0.37 s.
- The class does not enforce 64 to 2,116 tokens or the 200:1 ratio. The caller does, with `PixelLimits::product` and `check_aspect_ratio`, as the tool shows.
- PNG and JPEG are not read. Input is PPM.
- Windows was neither built nor tested. The new code has no OS-specific parts.

## 8. Proposal for the next step

1. **Run in borrowed cache slots.** The top slots of all layers already form one contiguous block (`src/engine/engine.cpp:2499`), which is what `encode` needs. Call `ExpertCache::lend`, encode into that block, continue with the prefill in the same loan, then `unlend`. At startup, check that the loan is at least `required_bytes(2116)` = 193,158,656 B. All writes into the block are already made by shaders. Measure the cost of the loan and the VRAM the encoder adds to a running engine.
2. **`Engine::prefill`:** the changes listed in section 5.4 of the M11.1 report: negative ids for image tokens, an image store, a position table by rank, and 248056 for the engram rows. The position table touches text kernels, so it needs its own paired speed test against the 1 % limit of D12.
3. **Several images per request (optional):** run all images through a block before loading the next one. At 256 tokens most of the time is the weight copy, so further small images should cost much less than the first. This needs one hidden state per image in the block.

Decision: whether the encoder's pinned memory is allocated at startup or with the first image. I would allocate it with the first image, so that a text-only session pays nothing.

## 9. Reproduction

```
nice -n 19 ionice -c 3 cmake --build build/gpu -j4
scripts/gpu_run.sh scripts/bench/m112_vision.sh ref      <mmproj-BF16.gguf>
scripts/gpu_run.sh scripts/bench/m112_vision.sh accuracy <mmproj-BF16.gguf>
scripts/gpu_run.sh scripts/bench/m112_vision.sh time     <mmproj-BF16.gguf>
scripts/gpu_run.sh scripts/bench/m112_vision.sh cold     <mmproj-BF16.gguf>
scripts/gpu_run.sh scripts/bench/m112_vision.sh memory   <mmproj-BF16.gguf>
scripts/gpu_run.sh ctest --test-dir build/gpu -R '^gpu_vision$|^gpu_quick$'
```

Raw output is in `bench/results/m11.2/` (not in git).
