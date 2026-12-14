# Task M9.2 report: maavo-server end to end on the real engine

Status: done. The server ran on UD-IQ4_XS (expert cache, adaptive MTP speculation k<=3, batched prefill) and served every request type below. All server runs went through `scripts/gpu_run.sh` (systemd user unit `maavo-server-m92`, started with `bench/results/m9.2/start_server.sh`); the unit is stopped. No GPU hang (`gpu_busy_percent` 0 after the runs, no "MES failed" in the kernel log of the last 2 h). Strata was not touched (it was not running). M6.2 held the lock for a batch while my last run waited; it did not interfere.

Server config: `--exec window --coop --experts cache --cache-profile bench/results/m2.3/expert_profile_iq4xs.bin --ctx 20480 --spec 3 --spec-adaptive --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --port 8081`, batched prefill chunk 2048, staging 192 MiB, scratch 462 MiB; cache 171 slots/layer (66.8% of experts resident). Raw logs and requests: `bench/results/m9.2/` (`server.log`, `server2.log`, `server3.log`, `*.sse`, `*.out.json`, `client.py`).

## 1. Code changes
- `src/server/engine_backend.{h,cpp}`: `EngineBackendOptions::batched_prefill` (default true) -> `EngineBackend::prefill` calls `Engine::prefill`. Greedy: the engine's argmax. Sampled: `want` logits of the last position to the host, `sampling::process` + `d.sample(rng64(seed, 0, 0))` (CPU reference, same distribution and RNG index 0 as the GPU draw; it is the host draw because `Engine::prefill` only returns an argmax). If the engine has no prefill scratch the request fails with an error (no fallback). `GenResult::setup_ms` added.
- `src/tools/server/main.cpp`: `--prefill batched|teacher` (default batched), `--prefill-chunk` (2048), `--prefill-stage` (96), `--no-default-sampling`.
- `src/engine/engine.{h,cpp}`: **small shared change**: `Engine::n_vocab()` accessor (needed for the host sampling row). Nothing else outside `src/server` / `src/tools/server`.
- `src/server/api.{h,cpp}`: `ServerOptions::use_default_sampling / default_sampling / default_sampling_source`; `check_sampling` starts from the defaults, so a parameter the request omits keeps the default; the request log line now has `setup=`, `prefill=`, `decode= (N tok/s)`, `total=` (tok/s = (generated-1)/decode_ms, because the first token comes from the prefill).
- Test `srv_default_sampling_fills_omitted_parameters` added: 22 server tests, 0 failed (`build_m92/maavo_tests srv_`; ctest `server_api` passes).

## 2. Default sampling: source and values
Source: the GGUF metadata keys `general.sampling.temp`, `general.sampling.top_k`, `general.sampling.top_p` of the UD-IQ4_XS file (read at startup, logged; a missing key is a startup error, not a guess). Values in this file: **temperature 1.0, top_k 20, top_p 0.95**. The GGUF has no min_p, presence or repetition penalty key, so none is applied; I did not take values from a model card (I could not verify one for this model offline) and in particular did **not** add a presence penalty. These are the model's general settings; the file does not distinguish a "thinking mode" set. Behaviour: each omitted parameter takes the default (`temperature` omitted gives 1.0; a request with `temperature: 0.7` and no `top_k` gets top_k 20, top_p 0.95); explicit `temperature: 0` stays greedy (verified in the unit test and on the server: sampling reported `greedy`). The response notes (header `X-Maavo-Notes`, `maavo.notes`) say when defaults were applied. `--no-default-sampling` gives greedy defaults.

## 3. Requests tested (UD-IQ4_XS, server up, one at a time; decode tok/s from the server log, TTFT measured by the client at the first content or reasoning delta)
| Test | prompt tok | gen tok | prefill ms | decode ms | decode tok/s | TTFT s (client) | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenAI non-stream, greedy, thinking off ("17*23") | 38 | 3 | 684 (first request) | 92 | n/a (3 tokens) | n/a (non-stream, total 0.80 s) | "391" |
| OpenAI stream, thinking on, default sampling | 33 | 361 | 551 | 3710 | 97.04 | 0.565 | reasoning_content then content |
| OpenAI non-stream, default sampling (haiku) | 29 | 284 | 291 | 2716 | 104.20 | n/a (total 3.013 s) | ok |
| Tool call, non-stream, greedy | 200 | 25 | 411 | 287 | 83.62 | n/a (total 0.71 s) | `tool_calls` get_weather {"city":"Paris"}, finish tool_calls |
| Tool result round trip (assistant tool_calls + tool message) | 230 | 18 | 255 | 192 | 88.54 | n/a (total 0.46 s) | "The weather in Paris is currently 14°C with overcast skies." |
| Tool call, stream | 200 | 25 | 233 | 218 | 110.09 | 0.444 | tool_calls delta with id, name, arguments |
| Anthropic /v1/messages stream, thinking enabled | 32 | 300 (length) | 274 | 2648 | 112.92 | 0.280 | events: message_start, ping, thinking block (thinking_delta x199, signature_delta), text block (text_delta x63), message_delta, message_stop |
| Anthropic stream, thinking off (default) | 28 | 4 | 211 | 76 | 39.47 (4 tokens) | 0.217 | "Bonjour !" |
| Multi-turn, 3 turns, T=0.7 seed 7, thinking off | 39 / 125 / 170 | 60 / 21 / 5 | 237 / 235 / 251 | 566 / 180 / 47 | 104.24 / 111.11 / 85.11 | n/a | turn 2 "Your favourite number is 42, and 42 x 3 = 126", turn 3 "Your name is Ada." (context kept) |
| **Long prompt**, stream, greedy, thinking off, first long request after start (cold) | 15558 | 145 | **23499** | 1676 | 85.92 | **23.519** | correct 2-sentence summary |
| Long prompt, same, 2nd and 3rd run | 15558 | 145 | 7355 / 7355 | 1423 / 1416 | 101.20 / 101.72 | 7.370 / 7.363 | identical request |

Notes on the long prompt: 15558 tokens in 7355 ms is 2115 tok/s (the M6.1 report has 2614 tok/s at 16K; the first server session also measured 5981 ms = 2601 tok/s for an identical request, after a 16.2 s cold run; the difference between 5981 and 7355 ms was not explained, my guess is expert-cache state or other GPU load, not tested). The very first long request pays a cold cost (16.2 s and 23.5 s in two sessions). In the first session that request also showed 6.4 s between request arrival and the sum of prefill and decode (total 24285 ms vs 17840 ms); I added `setup=` to the log afterwards and the second cold run showed setup 9 ms and no gap, so the first gap is unexplained. Decode past 2048 positions works in window mode (the `engine.h` "below 2048" comment does not hold for the server path after batched prefill: decode ran at positions up to 15703 without error).

## 4. Batched vs teacher-forced prefill (HTTP, greedy, 3 runs each, server log `prefill=`)
| prompt tokens | batched ms (3 runs) | teacher-forced ms (3 runs) |
| --- | --- | --- |
| 38 | 352 / 290 / 263 | 236 / 187 / 182 |
| 200 | 391 / 344 / 344 | 1245 / 1005 / 984 |
| 1131 | 586 / 572 / 573 | 7196 / 6145 / 6140 |

Batched has a fixed cost of roughly 0.2 to 0.3 s per request (also visible in the table in section 3: 29 to 39 token prompts take 237 to 291 ms), so it is slower than teacher-forced at 38 tokens and 3 to 11 times faster at 200 and 1131. The crossover is between 38 and 200 tokens and was not located. I did not add a threshold (that would be a hidden mode switch; it is a design decision). The cause of the fixed cost was not investigated (candidate: per-layer expert staging in cache mode, 41 layers).

## 5. pi harness
`~/.pi/agent/models.json`: added provider `maavo` (baseUrl `http://127.0.0.1:8081/v1`, api `openai-completions`, apiKey "none", model id `qwen4-35b-a3b-ud-iq4_xs`, reasoning true, contextWindow 20480, maxTokens 4096).
Run: `pi --provider maavo --model qwen4-35b-a3b-ud-iq4_xs --no-session --no-extensions --no-skills -p "How many lines are in total across the files in this directory? Use the bash tool to find out, then answer with the number."` in a scratch dir with two files (1 and 2 lines). It worked: 2 requests (a tool call, then the answer), final text "The files in this directory contain **3 lines** in total (a.txt: 1 line, b.txt: 2 lines)." Wall 4.64 s. Server log: request 1 prompt 1532 tokens, gen 82, finish tool_calls, prefill 2208 ms, decode 857 ms (94.46 tok/s); request 2 prompt 1645, gen 55, prefill 758 ms, decode 585 ms (92.29 tok/s). pi sent no sampling parameters, so the GGUF defaults applied (visible in the notes). pi's reasoning and tool-call formats were accepted as is. Not tested: interactive pi, a long multi-step session, pi's own context handling near 20K.
The 2208 ms prefill of the 1532-token prompt versus 758 ms for 1645 tokens (and 572 ms for 1131 tokens in the table) was not explained.

## 6. Bugs and gaps found
- No bug in the HTTP layer showed up on the real engine (streaming, SSE events, tool calls, thinking, count_tokens all fine).
- Gap: a long batched prefill cannot be cancelled mid-call (`Engine::prefill` is one call); a client disconnect during the 16K prefill is noticed after it. Not tested.
- Gap: greedy continuation after batched vs teacher prefill is not bit-identical (M6.1 finding); not re-checked here. I did not compare seeded sampled outputs between the two prefill modes (they differ in the prefill numerics anyway).
- Not done: prefix reuse with batched prefill (flag untested), `tool_choice` and other refused options (unchanged).
