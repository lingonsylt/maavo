# Task M1.1 report: GGUF v3 reader, maavo-inspect, maavo pack v0 converter

Status: implemented, tested on synthetic GGUFs, and run header-only on the real UD-IQ4_XS shards.
**The real model was NOT converted** (as instructed). No GPU was used. No big file was read or checksummed.
Builds used `nice -n 19` and `-j2`. The only other process work was the test runs (tiny files) and one sanitizer build in the scratchpad.

## 1. Result in one table

| Item | Result |
|---|---|
| `scripts/test.sh` (linux-release) | passes: ctest 2/2 (`unit_tests`, `schema_validation`) |
| `maavo_tests` | 132 tests, 0 failed. 31 are new (4 quant types, 12 GGUF, 15 pack/CLI). The other 101 are the existing ones, unchanged |
| ASan + UBSan | the whole suite (132 tests, including the 31 new ones) passes in a sanitizer build (`-fsanitize=address,undefined`, built in the scratchpad, not committed) |
| `maavo-inspect` on real UD-IQ4_XS | routed experts 18.00 GB, engram 11.52 GB, total 32.03 GB: **match the plan** (exact bytes in section 3) |
| `maavo-pack --dry-run` on real UD-IQ4_XS | works, 45 ms; predicted pack 20,516,691,968 B (section 4) |
| Real pack write and `--verify` | **not run** (command in section 7) |

## 2. Files

New (all untracked; nothing committed):

| Path | Purpose |
|---|---|
| `src/core/quant/types.h/.cpp` | ggml type enum with official ids, block elems and bytes for the 11 plan-4.4 types and 12 extra listable types. Cites file:line in ggml.h / ggml-common.h. `row_bytes`, `tensor_bytes` (overflow-checked); unknown ids are `nullptr`, never guessed |
| `src/core/quant/blocks.h` | plain-C block structs with `static_assert` on sizes. No std. Compiles as C11 (gcc), C++20 (gcc) and HIP (`hipcc --offload-arch=gfx1101 --genco`, compile only, produced an 8 KB code object, nothing run) |
| `src/core/gguf/gguf.h/.cpp` | mmap GGUF v3 reader, multi-shard, typed KVs, lazy arrays, tensor table with data pointers, full validation |
| `src/core/pack/format.h` | v0 constants |
| `src/core/pack/classify.h/.cpp` | explicit name-pattern classifier; fails on any unmatched tensor |
| `src/core/pack/kv_codec.h/.cpp` | KV pairs to JSON header entries and data regions |
| `src/core/pack/layout.h/.cpp` | pack plan (all offsets, pure computation from the GGUF header) and JSON header builder |
| `src/core/pack/writer.h/.cpp` | sequential writer: 8 MiB `fwrite` chunks, `<out>.tmp` then rename, free-disk-space check |
| `src/core/pack/reader.h/.cpp` | `PackFile`: mmap, tensor views, `expert_unit(layer, expert_id)`, KV access, engram resolution |
| `src/core/pack/verify.h/.cpp` | byte-for-byte verification |
| `src/tools/inspect/main.cpp` | `maavo-inspect` |
| `src/tools/pack/main.cpp` | `maavo-pack` |
| `tests/gguf_writer.h` | synthetic GGUF writer and the tiny model (test helper) |
| `tests/test_quant_types.cpp`, `tests/test_gguf.cpp`, `tests/test_pack.cpp` | tests |
| `docs/reports/task_m1.1_inspect_ud-iq4_xs.txt` | full `maavo-inspect` output on the real shard 1 and 2 (1,017 lines, includes all 912 tensors) |
| `docs/reports/task_m1.1_pack_dry_run_ud-iq4_xs.txt` | full `maavo-pack --dry-run` output |

Changed:

| Path | Change |
|---|---|
| `src/platform/platform.h` | added `MapAdvice`, `MappedFile`, `MapResult`, `map_file_readonly()`, `unmap_file()` (+18 lines) |
| `src/platform/linux/linux_platform.cpp` | Linux implementation with `open`/`fstat`/`mmap(PROT_READ, MAP_PRIVATE)` and optional `madvise`; errors are `unavailable: <reason>` (+49 lines) |
| `src/platform/windows/windows_platform.cpp` | **forced by the interface**: an "unavailable" stub for both functions (+11 lines). Without it the Windows build of `maavo_tests` would not link. Not compiled here, no Windows toolchain. A Windows port should replace it with `CreateFileMapping` |
| `CMakeLists.txt` | new static library `maavo_formats` (above `maavo_platform`, because it needs file mapping and `maavo_platform` already depends on `maavo_core`), targets `maavo-inspect` and `maavo-pack`, the 3 new test files, `MAAVO_SOURCE_DIR` define, `-Wall -Wextra -Wpedantic` for the new targets. The tests depend on the two tools being built (CLI smoke test) |

No other existing source file was touched. `docs/archive/MASTER_PLAN.md` and `docs/spec/engine_architecture.md` were not edited. No `#ifdef` OS branches in shared code (checked with grep). Shared code uses `std::filesystem` and stdio only.

## 3. `maavo-inspect` on the real UD-IQ4_XS (shard 1 and 2, header only)

Command (took 6 ms):

```
maavo-inspect ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187.../UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

Shards are found from shard 1 (`split.count` = 2, `split.no` = 0 on shard 1 and 1 on shard 2, name pattern; `split.tensors.count` = 912 matches).

| Shard | Size | KVs | Tensors | Alignment |
|---|---|---|---|---|
| 1 | 20,516,282,464 B | 70 | 911 | 32 |
| 2 | 11,520,258,240 B | 3 | 1 | 32 |

Per-class totals (GB = 1e9 bytes; copied from the tool output):

| Class | Tensors | Bytes | GB |
|---|---|---|---|
| routed experts (all layers) | 123 | 18,001,952,768 | **18.002** |
| of which main layers (0..39) | 120 | 17,448,304,640 | 17.448 |
| of which MTP layer (block 40) | 3 | 553,648,128 | 0.554 |
| dense (non-MTP layers + head) | 760 | 2,113,450,496 | 2.113 |
| engram (`per_layer_token_embd`) | 1 | 11,520,258,048 | **11.520** |
| `token_embd` | 1 | 349,634,560 | 0.350 |
| mtp block (dense, non-expert) | 27 | 40,238,080 | 0.040 |
| **total** | 912 | **32,025,533,952** | **32.026** |

- Plan section 4.2 says routed experts 18.00, engram 11.52, token_embd 0.35, total 32.03 and "dense about 2.15". Here dense + mtp block = 2.154 GB. All match.
- The class sum equals the total of all tensor bytes exactly.
- Per type: IQ4_NL 11.520 GB (the engram), IQ4_XS 11.409, Q4_K 6.040, Q5_K 1.458, Q6_K 0.555, Q8_0 0.880, F32 0.093, BF16 0.071, F16 0.00007.
- MTP layer = 40, derived from names (a layer that owns `blk.N.nextn.*` tensors). The KV `qwen4exp.nextn_predict_layers` = 1 agrees (block_count 41).
- Every tensor (name, type, shape, exact bytes, absolute file offset) equals the independent gguf-py list `docs/spec/qwen4exp_ud-iq4_xs_tensors.tsv`. This is a test (`gguf_real_ud_iq4_xs_matches_recorded_tensor_list`), not a claim.
- No unknown ggml type ids and no unclassified tensors in this file (exit status 0).
- Full output: `docs/reports/task_m1.1_inspect_ud-iq4_xs.txt`.

Two other GGUFs on this machine were also inspected header-only, as a reader check on files the tests do not contain (read-only, no data touched):

| File | Result |
|---|---|
| `~/ai/models/gguf/qwen4-uncensored/Qwen4-35B-A3B-Uncensored-AD-IQ4_XS.gguf` (Atomic Chat AD-IQ4_XS; one file of 35,430,220,064 B, 66 KVs, 912 tensors) | Opens. All 912 tensors are classified, no unknown types. Routed experts 19,478,347,776 B (19.478 GB), engram 12,800,286,720 B (12.800 GB, inside the same file, no shard 2), dense 2.541 GB, token_embd 0.540 GB, mtp block 0.060 GB, total 35,419,213,312 B. `maavo-pack --dry-run` works: 41 layers x 256 experts; 3 expert unit sizes (IQ4_XS+Q4_K layers 1,703,936 B; Q5_K layers 2,162,688 B; the MTP layer 40 is Q8_0 with 3,342,336 B); predicted data section 22,627,885,056 B. Not packed |
| `mmproj-BF16.gguf` (0.903 GB, 334 tensors) | Opens; all 334 tensors are `v.*` / `mm.*` and are classified as vision (902,802,368 B). `maavo-pack` refuses it with a clear message (vision is not packed in v0) |

This also found and fixed a flaw in the inspect tool during the task: vision tensors had no row in the per-class table, so the sum check on the mmproj file said MISMATCH. It now has a vision row and says match.
## 4. `maavo-pack --dry-run` on the real UD-IQ4_XS

Command (45 ms, header read only, writes nothing):

```
maavo-pack <shard1.gguf> --dry-run
```

Layout (offsets are relative to `data_start`; file offset = `data_start` + offset):

| Region | Offset | Bytes | Entries |
|---|---|---|---|
| (prefix + JSON header) | file 0 | 2,457,600 (16 B prefix + 2,457,584 B header, 4096-aligned) | |
| kvdata | 0 | 8,949,396 | 3 long arrays |
| token_embd | 8,949,760 | 349,634,560 | 1 |
| dense | 358,584,320 | 2,113,458,176 | 760 tensors |
| mtp | 2,472,042,496 | 40,238,080 | 27 tensors |
| experts | 2,512,281,600 | 18,001,952,768 | 10,496 units (41 x 256) |
| data section (4096-padded) | | 20,514,234,368 | |

- **Predicted pack file: 20,516,691,968 B (20.517 GB, 19.108 GiB).** The engram (11.52 GB) is not in it. Source shard 1 is 20,516,282,464 B, so the pack is 409,504 B larger (the 2.4 MB header minus the GGUF's own header).
- Free space on /home: 140 GB (`df`), enough.
- Expert units: 40 layers have `unit_bytes` 1,703,936 (gate IQ4_XS 557,056 + up IQ4_XS 557,056 + down Q4_K 589,824); the MTP layer 40 has 2,162,688 (all Q5_K, 720,896 each). On the real file the parts are already multiples of 256 and every unit is an exact multiple of 4096, so alignment padding is 0 bytes (payload = unit region = 18,001,952,768 B).
- The dense region is 7,680 B larger than its tensors (256-byte alignment padding).
- The 3 KV data regions: `tokenizer.ggml.tokens` (248,320 strings, 3,860,078 B), `tokenizer.ggml.token_type` (248,320 x i32, 993,280 B) and `tokenizer.ggml.merges` (247,587 strings, 4,096,020 B).
- Engram reference: `per_layer_token_embd.weight`, shard 2, absolute file offset 192, 11,520,258,048 B, IQ4_NL.
- Full output: `docs/reports/task_m1.1_pack_dry_run_ud-iq4_xs.txt`.
- At real scale: the generated 2.4 MB header was written into a sparse 20.5 GB file with no data (test `pack_real_header_at_full_scale_in_a_sparse_file`) and opened by `PackFile`. The structural validation passed, the engram reference resolved against the real shard 2, and the open took 16 ms.

## 5. What was built and how it behaves

**Type table.** All 11 plan-4.4 types (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, IQ3_XXS, IQ2_XXS) plus Q4_0, Q4_1, Q5_0, Q5_1, Q8_1, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ3_S, IQ1_S, IQ1_M. Ids were checked against `ref/llama.cpp/ggml/include/ggml.h`. Other ids are unknown, for example Q8_K (15, intermediate only) and the fork-only 41, 42, 63 to 66. They are listed as `UNKNOWN(<id>)` and flagged. A test compares every table size against `sizeof` of the plain-C block structs.

**GGUF reader.**
- Version 3 only.
- Validates: magic, counts, key and string lengths, KV types, duplicate KVs and tensor names, 1..4 dims with no zero dim, `ne0 % block == 0`, `general.alignment` (power of two), tensor offset alignment, offset and size within the file, no overlaps between known-size tensors, `split.*` consistency across shards (including the file name pattern).
- Opening shard 2 as the entry point is refused with a pointer to shard 1.
- Arrays are only extent-checked at open. Elements are decoded on access (`u64_at`/`i64_at`/`f64_at`/`string_at`). The string index is built on first use.
- Typed KV access returns `nullopt` on a type mismatch or an out-of-range conversion (no silent wrap).
- Unknown-type tensors: listed, `size_known=false`, `data=nullptr`, `tensor_data_size()` returns an "unsupported" error.
- Nested arrays and non-v3 files are refused with a clear error.
- Robustness tests: truncation at every length of the header region, plus 1,500 single-byte corruptions each of a GGUF header and of a pack header. All fail cleanly (ASan/UBSan clean).

**Classifier.** Exact name patterns (the table is at the top of `classify.cpp`), taken from the tensor list of the real file.
- Roles: `dense`, `expert_unit` (`ffn_{gate,up,down}_exps`), `engram` (`per_layer_token_embd`), `token_embd`, `mtp`, `vision`.
- Any tensor matching no pattern makes `maavo-pack` fail, naming all unmatched tensors.
- Vision tensors (`v.*`, `mm.*`) are recognised but refused in v0, because the spec says vision is a separate `*.vision.maavo`, not built yet.

**Pack v0.** As specified in `engine_architecture.md` section 4, with these concrete choices (marked **[interpretation]** where the spec leaves room):
- Prefix: magic `MAAVOPK\0`, u32 version 0, u32 `header_bytes`. **[interpretation]** `header_bytes` is chosen so that `16 + header_bytes` is a multiple of 4096. That way the data section is 4096-aligned, which the rule "every region 4096-aligned" needs. `data_start = 16 + header_bytes`.
- **[interpretation]** All offsets in the JSON are relative to `data_start`. This removes the circular dependency between header size and offsets. The reader adds the base.
- Data section order: `kvdata | token_embd | dense | mtp | experts`. `kvdata` (long KV arrays) and `token_embd` are my additions to the spec's region list. `token_embd` has its own region so that the always-resident dense region does not carry the 0.35 GB lookup table.
- Dense and mtp tensors are 256-aligned within their region, in "execution order": layers ascending, then the head (`output_hc_*`, `output_norm`, `output`). **[interpretation]** The order inside one layer is a grouping (MTP prologue, attention-side hc, mixer, FFN-side hc, router and shared expert, ple, MTP head). It is not a kernel schedule. It should be refined when `docs/spec/qwen4exp_model.md` exists.
- Expert unit per (layer, expert): gate, up, down, each 256-aligned, unit padded to 4096, one contiguous block per layer table. The header's `experts.layers[].units[]` has `{expert_id, offset, gate:{offset,bytes,type}, up, down}` in storage order (identity in v0). Lookup is always by `expert_id` through the table; a test builds a reversed storage order and checks lookup by id against the GGUF slices.
- MTP layer: its dense tensors go in the `mtp` region, its experts follow the same unit layout in the experts region (layer 40 after layer 39).
- Engram: a reference `{tensor, shard_index, shard_path (absolute), shard_file, shard_size, offset (absolute inside the shard file), bytes, type, shape}`. A test searches the pack file bytes for the engram bytes and does not find them.
- KV pairs: every KV of shard 1, typed. Arrays with more than 256 elements, and strings that are not valid UTF-8, go to the `kvdata` region with `{offset, bytes, dtype, count}`. String arrays use `string_u32len` (u32 length + bytes per element); numeric arrays are the raw little-endian elements.
  - Exact 64-bit integers beyond 2^53 are stored as decimal strings (`"encoding":"decimal_string"`).
  - NaN and Inf are stored as `"nan"`/`"inf"` with `"encoding":"special_float"`.
  - Reason: `src/core/json` stores numbers as double.
- `source.shards[]`: path, file, size, `"sha256":"not computed"`. The converter does not compute sha256.
- Writer: `<out>.tmp` then rename; refuses an existing output without `--force`; refuses when free space is below pack size + 1 GiB.

**Reader** (`PackFile`).
- Validates the whole header at open: prefix, file size equals prefix + header + `data_bytes` exactly (truncation is detected), region and tensor bounds and alignment, tensor byte counts recomputed from type and shape, expert layer tables (ids form a permutation, unit slots distinct, parts inside units).
- `expert_unit(layer, id)` returns views of the unit and its three parts, with type and shape.
- `engram()` and the optional resolve step (`resolve_engram`): maps the recorded shard (`GgufFile` without shard resolution) and checks its size, tensor name, type, shape, offset and bytes against the reference. A missing shard is an error naming the path. `PackOpenOptions::engram_dir` is an explicit override.

**`--verify`.**
- Checks the table: tensor count, type, shape, size, role, layer.
- Compares every byte of every copied tensor and of every (layer, expert, part) slice against the GGUF, with the first differing byte reported.
- Proves every padding gap is zero.
- Compares all KVs (re-encodes each KV and compares the header entry; compares region bytes).
- Compares the shard sizes recorded in the header.
- The engram is checked by descriptor plus a 1 MiB head and tail window through the pack's own mapping. It is deliberately not a full compare of 11.52 GB against itself (same file, nothing copied).
- Tests flip one byte in a dense tensor, an expert slice and a padding byte, truncate the file, break magic and version, and verify against a different GGUF. All are detected.

**`maavo-inspect`.**
- Handles a GGUF (shard 1) or a pack, detected by magic.
- Prints shards, all KVs (arrays summarised: type, count, first elements), the tensor table, per-class and per-type totals, and the sum check.
- Exit status 3 means "listed fine but has unknown types or unclassified tensors". Both are flagged inline.

**`maavo-pack`.** `maavo-pack <gguf shard1> <out.maavo> [--verify] [--verify-only] [--dry-run] [--force] [--quiet] [--engram-dir DIR]`.

## 6. Tests added (31)

| File | Tests |
|---|---|
| `test_quant_types.cpp` (4) | ids, block sizes and struct sizes; plan-4.4 flags; unknown ids; row and tensor byte math with overflow |
| `test_gguf.cpp` (12) | typed KVs; lazy arrays; tensor table and data pointers; multi-shard resolution; split errors; split name parsing; unknown type; malformed files (magic, version, truncation, counts, KV type, nested arrays, string length, duplicates, dims); offset, alignment and bounds validation; classifier patterns; truncation and bit-flip robustness; **real file vs the recorded tensor list and per-class bytes** |
| `test_pack.cpp` (15) | round trip and verify; plan size equals file size; alignment rules; expert lookup by id (identity and reversed storage order); engram reference (not copied, resolves); missing engram shard and override; KV round trip (exact u64, NaN, non-ASCII and control characters, non-UTF-8, regions); corruption detection; converter refusals (unmatched tensor, unknown type, incomplete expert triple, vision tensor); execution order; **CLI** smoke test (`--dry-run` size equals the real size, `--verify`, no overwrite without `--force`, `--verify-only`, `maavo-inspect` on GGUF and pack, unknown-type exit 3); header corruption fuzz; **real-scale header in a sparse file**; large spans across write chunks (24 MiB tensor, ~7 MB string array) |

- The real-file tests print `SKIPPED: <path> missing` when the model is absent. They ran here, not skipped.
- Synthetic model: 3 layers (block 2 = MTP), 8 experts, expert tensors `[256,4,8]` in IQ4_XS, Q4_K and Q5_K, 2 shards with the engram in shard 2. The parts are not 256-multiples, so alignment padding is exercised (the real file has none).

## 7. How to run the real conversion later

Not run. For 20.5 GB of output:

```
build/linux-release/maavo-pack \
  ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  <dir on /home>/qwen4-ud-iq4_xs.maavo --verify
```

- It reads shard 1 (20.5 GB, mmap) and writes 20.5 GB sequentially, then re-reads both for the byte comparison.
- Expect it to fill the page cache (about 20 GB written plus the sources read). Run it with the Strata server stopped, or accept that it evicts cache.
- Never started with the real file. Time, throughput, and peak RSS are unmeasured.

## 8. Not done / not verified

- The real model was not converted, so real write throughput, the real `--verify` pass, and peak RAM are **unmeasured**.
  - Only the 24 MiB / 7 MB synthetic spans and the real-scale *header* were exercised end to end.
- No `fsync`, no O_DIRECT, no `posix_fadvise`: the writer uses stdio `fwrite` (portable, no OS code in shared files). After the real run the output may sit in dirty page cache; that is a consideration for the run, not a correctness issue.
- sha256 of the source shards is not computed (recorded as `"not computed"`, as the spec allows). Not run, per the "do not checksum the big files" rule.
- Windows: only the "unavailable" stub for `map_file_readonly`. The Windows build was not compiled. The reader and tools need a real mapping there.
- Vision (`*.vision.maavo`) is not implemented (refused with a clear message).
- `ModelConfig` (spec section 5) is outside this task and not built.
- Only shard 1's KVs go into the pack's `model.kv`; shard 2's three `split.*` KVs are not copied (the pack records the source shard list instead).
- The intra-layer tensor order inside the dense region is a v0 grouping (see section 5), to be refined with the model spec.
- UD-IQ3_XXS, UD-IQ2_XXS and Q8_0 files were not found under ~/ai or the Hugging Face cache, so they were not inspected. Their types are in the table, but that is untested on real files. The AD-IQ4_XS and the mmproj were inspected header-only (section 3); only the UD-IQ4_XS and the AD file have a dry-run plan.
- hipcc check of `blocks.h`: compile only; nothing was loaded or launched.

## 9. Proposed changes to the spec and plan (not applied; decision pending)

1. `engine_architecture.md` section 4: state that all JSON offsets are relative to `data_start = 16 + header_bytes`, that `16 + header_bytes` is 4096-aligned, and add the regions `kvdata` and `token_embd` (current text lists dense, mtp and expert units only).
2. Section 4: record the KV encoding (long arrays and non-UTF-8 strings in a region; exact 64-bit integers and non-finite floats as strings) and the `string_u32len` dtype.
3. Section 4: say the engram reference stores an absolute file offset plus the shard's recorded size. The reader checks the shard's tensor table, and `engram_dir` is the explicit relocation option.
4. Section 3: the reader opens split files only from shard 1 and refuses shard n > 1, and unknown type ids are known/unknown by table, with the table containing 23 ids. Add one sentence.
5. Plan 4.2 table: no change needed. The measured totals match (experts 18,001,952,768 B, engram 11,520,258,048 B, total 32,025,533,952 B).
6. For M1 exit criterion 2 ("GGUF parser lists every tensor of every target file"): UD-IQ4_XS and the AD-IQ4_XS file are done (header-only). UD-IQ3_XXS and UD-IQ2_XXS still need an `maavo-inspect` run once their files are on disk (cheap, header only).
7. The AD file packs its own engram inside the single GGUF, so its pack reference points at the same file (shard_index 1). The reader handles this (a test covers a single-file model with a plan), but the AD file was not converted.
