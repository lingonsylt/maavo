# Task M9.1 report: HTTP inference server (`maavo-server`)

Status: **implemented and tested on the CPU with a fake backend. The real-engine path has never run.** No GPU was used, no model was loaded, nothing was measured, nothing was committed. `docs/archive/MASTER_PLAN.md`, `src/kernels`, `src/gpu` and the internals of `src/engine` were not touched.

## What exists

| Piece | Files |
| --- | --- |
| Backend interface | `src/server/backend.{h,cpp}`: `GenerateBackend` (`apply_template`, `tokenize`, `piece`, `is_eog`, `generate(prompt, opts, on_token, cancel)`) |
| Fake backend | `src/server/fake_backend.{h,cpp}`: scripted output, byte tokens, delay / failure injection, concurrency counter |
| Real adapter | `src/server/engine_backend.{h,cpp}`: public `Engine` / `engine::prefill_window` APIs only |
| API layer | `src/server/api.{h,cpp}`: OpenAI chat / completions / models, Anthropic messages + count_tokens, health, SSE writers, request translation, FIFO queue |
| Output parsing | `src/server/output_parser.{h,cpp}`: UTF-8 holder, stop matcher, reasoning / content / tool-call parser |
| Prefix reuse logic | `src/server/prefix_plan.{h,cpp}` |
| HTTP/1.1 server | `src/server/http.{h,cpp}` (own code, thread per connection) |
| Platform sockets (D11) | `src/platform/platform_net.h`, `src/platform/linux/linux_platform_net.cpp`, **new** `src/platform/windows/windows_platform_net.cpp` |
| Tool | `src/tools/server/main.cpp` -> `maavo-server` |
| Build | `cmake/maavo_server.cmake` (new) and 3 lines appended to `CMakeLists.txt` (a comment and `include(cmake/maavo_server.cmake)` at the very end, after the GPU block) |
| Tests | `tests/test_server.cpp` (21 tests, prefix `srv_`), ctest entry `server_api` |
| Runbook | `docs/RUNBOOK_server.md` |

No third-party code was vendored: the HTTP server is written here, and JSON uses the existing `mj::Value` (`src/core/json.h`). There is no `third_party/` directory and no new licence to track. No Seppia code.

## Design in short

- **Pipeline per request:** JSON -> OpenAI-shaped request -> `tok::parse_chat_request` -> `render_chat` (native Qwen4 template, identical to llama.cpp per M1.2) -> `tokenize(parse_special=true)` -> `backend.generate` with a per-token callback -> UTF-8 holder -> `OutputParser` (reasoning / content / tool calls) -> stop matcher (content only) -> sink (JSON accumulator, OpenAI SSE, completions SSE, Anthropic SSE).
- **Thinking:** the generation prompt ends in `<think>` (on) or `<think></think>` (off); the parser starts in reasoning state iff it is on. Precedence of the request fields is in the runbook. OpenAI-style default on (`--thinking on|off`), Anthropic-style default off (Anthropic's own semantics).
- **Tool calls:** the `<tool_call><function=..><parameter=..>` text is parsed when its closing tag arrives and returned whole (OpenAI: one `tool_calls` delta with index, id, name and the complete arguments string; Anthropic: `content_block_start` tool_use, one `input_json_delta`, stop). Parameters are typed from the request's tool schema. Calls cannot be streamed argument by argument (not done).
- **Queue:** a ticket lock in `ApiServer`, FIFO, one generation at a time. `/health`, `/v1/models`, `OPTIONS` and `count_tokens` are not queued.
- **Cancellation:** `cancel()` polls `net_peer_closed` on the connection once per token, so a client that hangs up stops the generation (streaming and non-streaming; tested).
- **Errors** use the OpenAI or Anthropic error shape by route. A backend failure before the first byte is a 500 JSON body; after streaming started it is an `error` event / chunk.

## Sampling policy (explicit, not silent)

Greedy only. Absent or `temperature: 0` is greedy; `top_p`, `top_k`, `min_p`, `seed` are accepted then, because they cannot change the argmax. `temperature > 0`, presence / frequency / repeat penalties: **400 `unsupported_sampling`** naming the offending values. `--allow-greedy-fallback` turns that into an explicit mode: the request runs greedy and the response carries `X-Maavo-Notes` and a `maavo.notes` array, and the server logs a note. Also refused with 400: `n > 1`, `logprobs`, `top_logprobs`, `logit_bias`, `response_format` other than text, `echo`, `suffix`, `best_of > 1`, `tool_choice` `required` or a named function, image / audio / video content parts (there is no vision; the template would otherwise hand the model a placeholder it cannot see). Accepted but not enforced, reported in `X-Maavo-Notes`: `thinking.budget_tokens`, `disable_parallel_tool_use`. `parallel_tool_calls` and `metadata` are ignored without a note (they do not change what the server computes).

## Prefix reuse (what is possible today)

`engine.h`: one sequence timeline; `rollback(to_pos)` is valid only for `window_start() <= to_pos <= n_past()` (the recurrent-state snapshots of the last <= 4 positions). No arbitrary rewind, because the GDN state is not invertible and no per-position checkpoints exist before M7. `prefix_plan.cpp` therefore plans Continue (the new prompt extends exactly what was evaluated), Rollback (diverges inside the last window) or Reset, always leaving one prompt token to evaluate. The adapter acts on it only with `--prefix-reuse`, and not with `--spec` (refused at startup: the MTP cache would need the matching hidden states). Default is off: every request resets and prefills the whole prompt. Expectation (not measured): agent clients that resend history will mostly get Reset, because the template re-renders earlier assistant turns (reasoning moved into `<think>`, tool calls re-serialised) differently from the generated token stream. The planning logic is unit tested; the engine calls (`rollback`, partial prefill) are not.

## Verification (all on the CPU)

| Check | Result |
| --- | --- |
| `build_m91/maavo_tests srv_` (Release, `-DMAAVO_GPU=OFF`) | 21 ran, 0 failed (repeated runs, stable) |
| `build_m91/maavo_tests` (whole suite) | 214 ran, 0 failed |
| `ctest -R "server_api\|unit_tests"` | both passed |
| ASan + UBSan build, `srv_` | 21 ran, 0 failed, no reports |
| TSan build, `srv_` | clean on 3 consecutive runs, after fixing the two issues below |
| GPU configuration (`build_m91_gpu`, `maavo-server` target, hipcc offline compile, no GPU use) | `maavo-server` **links** with `maavo_server_engine` and `maavo_engine`; 0 warnings from `src/server` or `src/tools/server` |
| Manual: `maavo-server --fake` with curl | `/v1/models`, non-streaming and streaming chat, Anthropic stream, and the temperature refusal answered as expected; Ctrl-C / SIGTERM stops it |

Bugs found by my own tests and fixed: the whitespace-before-`<tool_call>` trim leaked a "\n" into content when tokens arrived one byte at a time (the unit test `srv_parser_tool_call_split_anywhere` feeds the same text in four chunk sizes and requires identical output); TSan found a use-after-destroy window in `HttpServer` (the connection thread notified the condition variable after releasing the lock, while `~HttpServer` could already be destroying it; same pattern fixed in `ApiServer::release_slot`).

What the 21 tests cover: UTF-8 holding byte by byte, stop matcher (partial matches, never leaks), parser (reasoning / content split across chunks, tool calls split at every chunk size, typed parameters, malformed and truncated calls come back as content and are counted), prefix plan, `/v1/models` `/health` CORS, keep-alive, chunked request body, `Expect: 100-continue`, garbage input, non-streaming and streaming chat (role chunk first, `reasoning_content` and `content` deltas, `finish_reason`, `include_usage`, `[DONE]`, multi-byte characters never split), thinking control (6 ways to switch it, server default, conflict error), OpenAI tool round trip (tools reach the template, call parsed to `tool_calls` with typed arguments, the result sent back renders `<tool_call>` and `<|im_start|>tool` correctly, streaming variant, `tool_choice: none`), Anthropic non-streaming (thinking / text / tool_use blocks, tool_result round trip, count_tokens, error shape) and the exact streaming event sequence (indexes, open / close order, `message_delta` stop reason and usage), completions (raw prompt, no interpretation of tag-like output, stream, token-id prompt), stop sequences and `max_tokens` finish reasons for both APIs, the sampling policy (greedy accepted; stochastic, penalties, `n`, logprobs, response_format, tool_choice required, images refused; fallback mode flagged), auth and error paths (401, bad JSON, empty messages, 405, context exceeded, backend failure streaming and not, server survives), client hang-up cancels a streaming and a non-streaming generation, four concurrent requests never run two generations at once.

## NOT verified (say so before relying on it)

1. **The real engine path.** `EngineBackend` compiles and links, but nothing was run: not a single token through the engine, not the tokenizer on the real GGUF through the server, not `--spec`, not `--prefix-reuse`, not `--experts cache`. The first-run commands are in the runbook.
2. **Clients.** Pi, the OpenAI SDK and the Anthropic SDK were untested at this stage. Check sampling parameters, reasoning fields and streaming options.
3. **Speed.** Nothing was measured. Per-token work inside the decode loop (piece decode, parser, SSE write, one `poll` on the socket) is unmeasured; with speculative commits it runs once per committed token on the generation thread. The runbook says to compare server tok/s with `maavo-run` only after measuring that overhead.
4. **Windows.** `windows_platform_net.cpp` is a stub (every call returns "unavailable: ..."); it was never compiled. No existing Windows file was edited. `maavo-server` on Windows reports "sockets unavailable" and exits. The CMake line that picks it (`WIN32` branch in `cmake/maavo_server.cmake`) is untested.
5. **Context length.** `engine.h` says window mode only handles positions below 2048. I did not check whether that is still true; the server does not enforce it and would return the engine's exception text as a 500.
6. **Streaming tool-call arguments** are not incremental, and `tool_choice` cannot be forced (no constrained decoding).
7. HTTP server limits: no TLS, no HTTP/2, no request pipelining beyond what the buffer holds, thread per connection with no connection cap, `net_connect` ignores its timeout argument. Meant for localhost / trusted LAN (default bind 127.0.0.1).

## Implementation notes

- **`engine::generate_spec` cannot stream** (it returns the whole vector) and its draft-length controller is in an anonymous namespace. I could not use it for SSE and copied its loop into `EngineBackend::generate_spec` with a fixed k (`--spec 1..3`) and a per-token callback; adaptive k is therefore unavailable in the server. Two copies of that loop now exist. Cleanest fix on the engine side: give `generate_spec` an optional token callback (and expose the controller), then delete the copy.
- **Prefill** goes through the single function `EngineBackend::prefill` (`engine::prefill_window` when speculative, otherwise `eval_window` in groups of 4, or `eval` per token outside window mode). Replace its body when the batched `Engine::prefill` exists.
- The generation prompt for thinking-on ends with `<think>` and the model's text starts as reasoning. If a model ever writes `</think>` without a `<think>` state (thinking off), the parser would treat the text before it as content (it only watches for `</think>` in reasoning state); not seen, not tested against a real model.
- Trailing whitespace of each reasoning / content section is dropped (the template trims it when rendering history); leading whitespace after `</think>` as well. The usage count `completion_tokens` counts delivered tokens and excludes the final end-of-generation token.
- The stop sequences are matched against content only, never against reasoning.
- `build_m91*/` directories are not covered by `.gitignore` (I did not edit it). `build_m91` (CPU config) and `build_m91_gpu` (GPU config, compile only) exist; the ASan and TSan build dirs were deleted.
- The CMake integration added `include(cmake/maavo_server.cmake)`.

## Commands

```
cmake -S . -B build_m91 -G Ninja -DMAAVO_GPU=OFF && cmake --build build_m91 --target maavo_tests maavo-server -j4
build_m91/maavo_tests srv_
build_m91/maavo-server --fake --port 8081
```
Real engine: see `docs/RUNBOOK_server.md`.
