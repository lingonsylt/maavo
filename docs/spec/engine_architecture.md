# Engine architecture

How the parts fit together, as of 2026-12-31. The model's math is in [qwen4exp_model.md](qwen4exp_model.md), the prefill in [prefill_design.md](prefill_design.md), what each design was measured to give in the reports that [STATUS.md](../STATUS.md) lists.

## 1. Source layout

| directory | content |
|---|---|
| `src/core/` | without HIP: GGUF reader, tokenizer base, quantized block formats and their CPU decoding, sampling rules, JSON, options (`args.h`) |
| `src/cpu/ref/` | operations of the CPU reference, the KL comparison |
| `src/gpu/` | device choice, memory with owners (`device.h`), virtual memory (`vmm.h`), code objects and launches (`module.h`), matrix kernels per block format, the general sampler |
| `src/kernels/hip/` | device code that every engine may use |
| `src/models/<name>/` | one engine per model: config, text rules, kernels, engine, server program, CPU reference, tools |
| `src/server/` | HTTP, the OpenAI and Anthropic interfaces, output parsing. Knows no engine, only `Backend` |
| `src/platform/` | everything that depends on the operating system |
| `src/tools/`, `src/dashboard/` | doctor, inspect, tokenize, spill benchmark; the dashboard |
| `tests/` | unit tests, GPU tests, and an emulator that runs the decode kernels on the CPU (`tests/emu/`) |

Rules: `src/core` and `src/cpu` never include HIP headers. An engine does not include files of another one. The kernels of a tuned engine are recorded in `kernels.sha256`, and the test `kernels_unchanged_<name>` fails when they change.

**Device code** is compiled when the project is built, not when it runs: `hipcc -S` for gfx1101, then a pass over the assembly that sets cache policies, then the assembler (`cmake/maavo_gpu.cmake`). The code objects are embedded in the program. `MAAVO_ROCM` names the SDK (default `~/.local/opt/rocm-sdk-7.13`); the host code links only its `libamdhip64`. A build with `-DMAAVO_GPU=OFF` needs no SDK and leaves out the engines.

## 2. The Qwen4 engine: files

`src/models/qwen4/engine/`. `engine.h` is the interface; `Engine::Impl` in `engine_impl.h` is what its source files share.

| file | content |
|---|---|
| `engine_open` | binds the tensors, divides the memory, uploads the weights |
| `engine_memory` | the KV cache and the expert cache in the VRAM, and how they grow and shrink |
| `engine_decode` | the window pass: 1 to 5 tokens of the trunk in one launch |
| `engine_draft` | the MTP block: its chain of drafts, the vocabulary of its head |
| `engine_round` | a speculative round out of the two |
| `engine_head` | the output head and the sampling of its rows |
| `engine_prefill` | prompts, with images |
| `engine_state`, `engine_park`, `engine_spill` | checkpoints of a sequence, parked sessions in pinned memory, their files |
| `engine_sessions` | several sessions in one window pass |
| `engine_ops` | one launch per operation: the reference for the kernels of the window pass |
| `expert_cache` | which experts are in VRAM |
| `decode_program` | the table that tells the persistent kernels what to do |
| `prefill`, `vision_gpu`, `recurrent`, `head_sketch`, `moe` | batched prefill, image encoder, recurrent state, sketch of the output matrix, expert kernels of `engine_ops` |
| `spec` | the generation loop, and the number of drafts per round |

`src/models/qwen4/server/`: `engine_backend` serves one request at a time and decides which session a request continues; `scheduler` batches several (`--concurrent`).

## 3. Where the data lies

The regular model with 128K positions and the settings for a connected monitor:

| data | place | size |
|---|---|---|
| all experts (41 blocks of 256), output matrix, embeddings of the draft vocabulary | pinned host memory | 17.1 GiB |
| other weights, with a 3-bit sketch of the output matrix | VRAM | 1.8 GiB |
| expert cache | the rest of the VRAM but 3 GiB, which stay free for other programs | about 10 GiB |
| KV cache | grows into the topmost rows of the expert cache | up to 1.6 GiB |
| scratch memory of the prefill | borrowed from the same rows while it runs | up to 1.3 GiB |
| token embeddings, engram table (11.5 GB) | the mapped model file | page cache |
| parked sessions | pinned host memory, then files | `--park-mib`, `--park-spill` |

All virtual memory is mapped when the engine opens. Afterwards the driver only gives and takes whole rows of the expert cache, each a plain allocation, between two passes.

**Expert cache.** One cell holds one expert (1.7 MB). The trunk layers share their cells; a table per layer tells the kernels where each expert is, in a cell or in host memory. An expert that a pass misses crosses the PCIe link once, into a free cell, and is computed from there. The weakest experts leave (least frequently used, with decay). Rows of cells outside of the arena follow the free VRAM: `Engine::follow_vram()` looks at the driver's counter before every pass and gives rows back when another program needs memory.

## 4. A window pass

One launch of a persistent kernel (`kernels/decode_shell.h`) that keeps all workgroups on the card for the whole pass. Its phases are functions without inlining, chosen by the types of the matrices and called through the table; barriers of our own separate them. For each of the 40 blocks:

1. hyper-connection: the four residual streams → the input of the block (`decode_hc.h`)
2. gated delta net (30 blocks, `decode_gdn.h`) or sparse attention (10 blocks, `decode_qsa.h`): an indexer picks the 512 best groups of 4 positions, and attention reads only these
3. hyper-connection again
4. router and experts (`decode_moe.h`): 8 of 256, and a shared one

Behind the last block, the head (`decode_head.h`): the sketch bounds every row of the output matrix, and only the rows that can be among the best are computed. The matrix itself stays in host memory. `--head full` computes all of them.

Three things run beside the phases: two **streamers** read the weights of the next phases into the Infinity Cache, **miss lanes** fetch missing experts, and a **watch** keeps the PCIe link awake, because its first read after a pause takes 70 µs.

## 5. A speculative round

1. The MTP block drafts up to 3 tokens, one after the other. After each it decides whether another one is worth its time (the **gate**; `DraftGate`).
2. The host sees each draft in pinned memory as soon as it is drawn, and stages its embedding and its engram rows.
3. The window pass evaluates the last token and the drafts, verifies them and draws the next token in the same launch.

The distribution of the output is exactly that of sampling without drafts. For this, whether draft j is verified may depend only on what was known before it was drawn. Requests that the kernels do not cover (penalties, no top-k) take single steps through the general sampler, and say so once in the log.

## 6. A request

1. The backend looks for the session with the longest common prefix: the live one, a parked one, or one in a file.
2. It goes on from the end of that session if all of it is a prefix of the prompt, otherwise from the last checkpoint in front of the first difference. A checkpoint holds the recurrent states, which cannot be rolled back; keys and values are still there.
3. The rest of the prompt runs through the prefill in chunks of up to 4096 tokens.
4. Rounds until the reply ends. The session stays live. When another request needs the engine it is parked.

## 7. What every change must keep

- **The result does not depend on how the work was cut**: tokens per pass, chunks of the prefill, workgroups, streamers, what the expert cache holds, whether the prefix was reused. Tests compare bits.
- **Only shaders write expert cells and tables.** A copy by a DMA engine would leave old lines in the caches of the card.
- **A kernel waits for the host only with a way out** (30 s, then it gives up), and while it waits, the host queues nothing that can block.
- **Failures are loud.** After an error in a pass the cache refuses further use, wrong table pointers are counted by the kernels and end the pass, and a probe that fails reports `unavailable: <reason>`.
- **KV positions are checked twice**: by the host at every launch, and with `MAAVO_KV_GUARD=1` by the kernels. The KV cache shares memory with the experts, so an overrun would not fault, it would corrupt weights.

## 8. The CPU reference

`src/models/qwen4/ref/` evaluates the model in F32 on the CPU, row by row from the file. It is slow and simple, and it is what the kernels are compared with: per layer (taps), in the routing, and in the logits. `ExecMode::Ops` is the second reference, on the card.

## 9. Tests

See the [test runbook](../RUNBOOK_tests.md). Tests that need a model file or the card say `SKIPPED: <reason>` when it is missing.
