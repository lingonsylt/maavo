# Runbook: maavo-server (task M9.1)

Status: the server, the fake backend and the CPU tests exist and pass. **The real-engine path ran end to end in task M9.2** (`docs/reports/task_m9.2_report.md`; script `bench/results/m9.2/start_server.sh`: UD-IQ4_XS, expert cache, adaptive MTP speculation, batched prefill, ctx 20480, port 8081).

## Quick start (2026-12-15, current defaults)

```
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=ON -DMAAVO_REF_MARCH=znver4 -DMAAVO_ROCM=$HOME/.local/opt/rocm-sdk-7.13
cmake --build build_release -j4
systemd-run --user --unit=maavo-server --working-directory=$PWD scripts/serve.sh      # stop: systemctl --user stop maavo-server
```
`scripts/serve.sh` runs UD-IQ4_XS with the expert cache, adaptive MTP speculation, batched prefill (chunk 4096), ctx 131344 and prefix reuse across turns, on 127.0.0.1:8081 (extra arguments are passed on, e.g. `--host 0.0.0.0 --api-key KEY`). It holds the GPU lock while it runs, so GPU tests and benchmarks wait. Open takes about 21 s. Checked 2026-12-15: chat, tool calls, Anthropic streaming, a 20,558-token prompt (8.8 s cold) and its follow-up turn with 20,558 tokens reused (0.77 s).
It also switches on the changes of 2026-12-24 (`scripts/serve_env.sh`, `docs/reports/round_2026-12.md`). To turn one off until the next start, for example when the desktop stutters: `MAAVO_SHELL_KERNELS=0 maavo restart` (this also turns off `MAAVO_HC_FUSED`, which needs it). The others are `MAAVO_HC_FUSED=0`, `MAAVO_SPEC_GATE=0`, `MAAVO_ROUND_OPTS=0`, `MAAVO_CACHE_REFILL_WGS=0` and `MAAVO_CACHE_ADMIT_MARGIN=0`. A restart drops all sessions.
Clients: OpenAI base URL `http://127.0.0.1:8081/v1`, Anthropic base URL `http://127.0.0.1:8081`, any API key. One request at a time (FIFO queue).
The "Limits" section below predates M6 and M7: window mode now runs to 131344 positions, and prefix reuse works with speculation (engine checkpoints, M7.1).

## Two models

`scripts/maavo.sh models` lists the tested models (`config/setups.tsv`). `maavo start --model abliterated` starts the second one, `maavo start` the regular one; `maavo restart` keeps the one that runs. Only one fits in RAM at a time. Clients use the model name `auto` and need no change when you switch, see "Model name".

Each model names its engine in `config/setups.tsv`, and each engine is a server program of its own (`docs/RUNBOOK_new_model.md`). This page describes the one of Qwen4, `maavo-server`. `maavo models --all` also lists models whose engine is correct but not fast yet, now Gemma 4 (`maavo start --model gemma4`): text only, one request at a time, no drafting, a context of 32768.

## Build

```
cmake -S . -B build_m91 -G Ninja -DMAAVO_GPU=OFF          # CPU only: server with --fake, and the tests
cmake -S . -B build/linux-release -G Ninja                 # GPU build: MAAVO_GPU defaults to ON when the user-level ROCm SDK exists
cmake --build <dir> --target maavo-server -j4
```

`maavo-server` links the engine only in the GPU configuration (`MAAVO_SERVER_WITH_ENGINE`). A CPU-only binary answers `--model` with an error and runs `--fake`.

## Tests (CPU, no GPU, no model)

```
ctest --test-dir build_m91 -R server_api --output-on-failure        # 37 tests, prefix srv_
build_m91/maavo_tests srv_                                          # same, direct
```

## Protocol check without the GPU

```
build_m91/maavo-server --fake --port 8081 &
curl -s localhost:8081/v1/models
curl -s localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}'
curl -sN localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
curl -sN localhost:8081/v1/messages -d '{"max_tokens":50,"stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

The fake answers one canned sentence, tokenised byte by byte. Its "prompt tokens" are bytes, not model tokens.

## First run with the real engine (GPU free, no other model server running)

All GPU commands go through `scripts/gpu_run.sh`. Model: UD-IQ4_XS shard 1 (the path used by the M5 scripts: `~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/*/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`).

Plain greedy decode, the configuration closest to what `maavo-run` tested in M2.2:
```
scripts/gpu_run.sh build/linux-release/maavo-server --model "$MODEL" --exec window --coop --experts auto --ctx 4096 --port 8081
```

**Defaults since M5.5 (real engine, `--exec window`):** speculative decoding is ON (adaptive draft length k <= 3, `--mtp-list config/draft_vocab_corpus.i32` relative to the working directory, `--mtp-vocab 32768`); `--no-spec` or `--spec 0` turns it off, `--spec K` selects a fixed k. The updated MTP block (M5.4) is looked up explicitly: with speculative decoding on and no `--mtp-file`, `~/ai/models/gguf/unsloth-qwen4/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` is used when it exists and the model's own block 40 experts are not already Q4_K (the IQ2_XXS file has the updated block); every decision is logged at start (`mtp-file lookup: ...`); `--no-mtp-file` disables the lookup. A client disconnect or cancel aborts a long batched prefill between chunks (about 0.8 s at 16K context).

Speculative decode (MTP, k = 3), the M5.2 configuration:
```
scripts/gpu_run.sh build/linux-release/maavo-server --model "$MODEL" --exec window --coop --experts auto --ctx 4096 \
    --spec 3 --mtp-vocab 32768 --mtp-list config/draft_vocab_corpus.i32 --port 8081
```

Adaptive draft length (M5.3): add `--spec-adaptive` (draft length 1..K chosen per round by `engine::DraftController`; K is the `--spec` value). Since M7.21b it weighs the draft lengths with a fixed cost table; `--spec-clock-cost` uses measured times as before. `--spec-static-cost` additionally keeps a sampled request out of passes shared with other requests, so that its output is reproducible.

Expert cache (M4.1): add `--experts cache --cache-profile config/expert_profile_iq4xs.bin` (plus `--cache-slots N` / `--cache-reserve MiB` if needed).

Smoke test after start (the model load takes a while; the log line `listening on` marks readiness):
```
curl -s localhost:8081/health
curl -s localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"enable_thinking":false,"max_tokens":16}'
```
Then compare with `maavo-run --prompt "..." --no-think --n 16` on the same prompt: the generated text must be identical (both are greedy over the same template and tokenizer). Run the same prompt with and without `--spec 3`: M5.2 says the outputs are identical (greedy requests, `temperature` absent or 0).

Sampled request (M5.3), reproducible through `seed` (same prompt, parameters, seed and decode mode give the same text; the plain and the speculative decode mode draw from the same distribution but not the same text):
```
curl -s localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"Tell me a joke."}],"enable_thinking":false,"max_tokens":64,"temperature":0.7,"top_p":0.95,"top_k":20,"seed":42}'
```

## Limits that apply today (read before judging a failure)

- **Context.** `--ctx N` is the engine's KV capacity (default 4096). The server refuses prompts of N tokens or more (400 `context_length_exceeded`) and ends a generation with finish_reason `length` when the context is full. `engine.h` documents that window mode only supports positions below 2048 ("the indexer top-k path is not part of the window kernel"). I did not check whether that comment is still true; if a request goes past 2048 in window mode the engine throws and the server answers 500 with the engine's message. A 128K agent session needs the later milestones (M6/M7).
- **Prefill** is batched (`Engine::prefill`, `--prefill batched`, the default; `--prefill-chunk 2048`, `--prefill-stage 96`); `--prefill teacher` selects teacher-forced windows of 4. Batched has a fixed cost of about 0.2 to 0.3 s per request and is slower than teacher-forced at 38 prompt tokens and faster at 200 (the crossover in between was not located; M9.2 report). A sampled request draws its first token on the host from the last position's logits.
- **Default sampling.** A request that omits a sampling parameter takes the GGUF's `general.sampling.*` value (temp 1.0, top_k 20, top_p 0.95 for this model); `temperature: 0` is greedy. `--no-default-sampling` restores greedy defaults.
- **One request at a time.** Others wait in a FIFO queue (`/health` shows `queued`).
- **Prefix reuse is off by default.** The production launcher enables it with engine checkpoints. See "Prefix reuse".
- **Text and images.** Images need `--mmproj`, see "Images". Audio and video content parts are refused with 400.

## Model name

`/v1/models` lists one model, **`auto`**: the one that is loaded (its real name is in `loaded_model`). Put `auto` in the settings of a client and it keeps working after a switch.

| `model` in the request | Result |
|---|---|
| `auto`, empty or absent | the loaded model answers |
| the name of the loaded model (`qwen4-35b-a3b`, `qwen4-35b-a3b-uncensored`) | the same; use it when a job must not run on another model |
| anything else | 404 `model_not_found` with both names; nothing runs |

Replies always give the real name of the model that answered. A request never switches models: that restarts the engine and drops every session. Switch with `maavo restart --model NAME` or on the dashboard. Clients that use a second model name for small jobs (titles, summaries) need `auto` there too.

## Pointing clients at it

OpenAI SDK / curl: base URL `http://127.0.0.1:8081/v1`, any API key (or the `--api-key` value).
```
python -c "from openai import OpenAI; c=OpenAI(base_url='http://127.0.0.1:8081/v1',api_key='x'); print(c.chat.completions.create(model='auto',messages=[{'role':'user','content':'hi'}],temperature=0).choices[0].message)"
```
Anthropic SDK: base URL `http://127.0.0.1:8081` (the SDK appends `/v1/messages`), any key; `max_tokens` is required by the API. Thinking is **off** unless the request sends `thinking: {type: "enabled"}`.

### pi harness

Add this entry under `providers` in `~/.pi/agent/models.json`. Preserve any existing providers.
```json
"maavo": {
  "baseUrl": "http://127.0.0.1:8081/v1",
  "api": "openai-completions",
  "apiKey": "none",
  "compat": { "supportsDeveloperRole": false, "supportsReasoningEffort": false },
  "models": [ { "id": "auto", "name": "auto (maavo, the loaded model)", "reasoning": true,
                "input": ["text", "image"], "contextWindow": 131072, "maxTokens": 16384,
                "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 } } ]
}
```
Set `contextWindow` to the server's `--ctx` (a window larger than the engine's context only produces 400s).

For a repeatable check with the installed Pi CLI, see [Pi follow-up measurements](reports/pi_short_workspace.md). Its isolated provider uses greedy tool calls and disables thinking. Check the following settings for your normal session.
1. Omit `temperature`, `top_p` and `top_k` to use the GGUF defaults. Test with `pi --provider maavo --model auto -p "..."`.
2. pi reads thinking from `reasoning_content` (what the server sends); if it expects another field name it will show no thinking. The server's `--thinking on|off` sets the default for requests that do not say.
3. Tool calls: the model's `<tool_call>` text is turned into `tool_calls` (non-streaming and streaming). A call that cannot be parsed comes back as content text and the log line ends with `MALFORMED-TOOL-CALL`.

## Endpoints

| Endpoint | Notes |
| --- | --- |
| `GET /v1/models`, `GET /health` | `/health` is never queued and needs no API key. |
| `GET /metrics?since=SEQ` | Numbers for `maavo-dashboard` (M13.1): running requests with live progress, and those finished after sequence number SEQ (the last 256 are kept), and the `--profile` name the server was started with ("custom" without one). Never queued, no API key, no request text; answers only programs on this PC (403 for other hosts and for web pages). |
| `POST /cancel?id=N` | Stops running request N (the `id` in `/metrics`); its client gets the text written so far as a cut-off reply. Same access rule as `/metrics` (M13.2). |
| `POST /v1/chat/completions` | messages, tools, tool_calls, streaming (SSE, `stream_options.include_usage`), `reasoning_content`, `max_tokens` / `max_completion_tokens`, `stop`. |
| `POST /v1/completions` | raw prompt (string, one-element array, or token ids), no template, output not interpreted, streaming. |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic: system, text / tool_use / tool_result / thinking blocks, tools, streaming events (`message_start`, `ping`, `content_block_*`, `message_delta`, `message_stop`), `stop_sequences`, `thinking`. |

Options: `--api-key KEY` (checked as `Authorization: Bearer` or `x-api-key`), `--host` (default 127.0.0.1; there is no TLS: do not expose it), `--max-tokens-cap N`, `--quiet`.

### Thinking control

The generation prompt ends with `<think>` (thinking on) or `<think></think>` (off). Order of precedence per request: `chat_template_kwargs.enable_thinking`, `enable_thinking`, `thinking.type` (`enabled`/`adaptive`/`disabled`), then `reasoning_effort` / `reasoning.effort` / `output_config.effort` (`none`→off, `minimal`/`low`→low, `medium`/`high`→high, `xhigh`), then the server default (`--thinking on|off`, default on for OpenAI-style requests, off for Anthropic requests). Conflicts (for example `enable_thinking:false` with `reasoning_effort:"high"`) are the template's own error, returned as 400. The reasoning goes to `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic; their `signature` is empty: there is no signing key). `thinking.budget_tokens` is accepted but not enforced and is reported in `X-Maavo-Notes`.

### Tool calls

Tools are rendered by the Qwen4 template (`<tools>` block, call format `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`). Parameter values come back typed from the tool's JSON schema (`integer`, `number`, `boolean`, `object`, `array`; a parameter with no declared type, or one that does not parse as its type, stays a string). `tool_choice` `auto` and `none` work; `required` or a named function is refused with 400 (it cannot be enforced without constrained decoding). `parallel_tool_calls` and `disable_parallel_tool_use` are not enforced.

### Sampling

A request is **greedy** when `temperature` is absent or 0 and no penalty is set (`top_p`, `top_k`, `min_p` cannot change the argmax then and are accepted). Otherwise it is sampled on the GPU (M5.3; semantics in `src/core/sampling.h`):

| Parameter | Meaning |
| --- | --- |
| `temperature` | > 0 samples, 0 or absent is greedy (default greedy; the server does not apply OpenAI's default of 1.0). |
| `top_k` | keep the k largest logits (ties at the boundary are kept); 0 or negative = off. |
| `top_p` | smallest set of the largest logits with mass >= top_p (ties kept); 1 = off. |
| `min_p` | keep tokens with probability >= min_p x the maximum; 0 = off. |
| `presence_penalty`, `frequency_penalty` | OpenAI/llama.cpp: `z -= count x frequency + (count > 0) x presence`. |
| `repeat_penalty` or `repetition_penalty` | llama.cpp: `z <= 0 ? z x p : z / p`; 1 (or 0) = off. |
| `repeat_last_n` or `penalty_last_n` | history window of the three penalties, default 64 (llama.cpp's default), -1 = prompt + output, 0 = off. The window includes the prompt tokens. |
| `seed` | integer in [0, 2^53). Absent: a random seed. The seed in use is reported in `maavo.seed` of JSON bodies. |

Order: penalties, temperature, top_k, top_p, min_p, then the draw. Invalid values (negative temperature, `top_p` > 1, a negative repeat penalty, a non-integer seed, ...) are refused with 400 `invalid_value`, never clamped.

With `--spec K` a sampled request uses exact speculative rejection sampling against the MTP draft head (needs the reduced head, `--mtp-vocab 32768 --mtp-list ...`; with the full head the request fails with an "unavailable" error instead of falling back): the tokens have the same distribution as plain sampling, the acceptance rate falls with the temperature (see docs/reports/task_m5.3_report.md for numbers).

Still refused with 400 (`unsupported_parameter`): `n > 1`, `best_of > 1`, `logprobs` / `top_logprobs`, `logit_bias`, `response_format` other than text, `echo`, `suffix`.

`--allow-greedy-fallback` only matters when the backend cannot sample (the engine was not started with `--exec window`): such a server answers a request for `temperature > 0` or a penalty with 400 `unsupported_sampling`; with the flag it runs greedily instead and the response says so (`X-Maavo-Notes` header, `maavo.notes` array in JSON bodies, a log line). A window-mode server never uses it.

## Images

`maavo start` turns images on for both models: `config/setups.tsv` names the vision file. If that file is missing, the server starts without images and `maavo start` says so. By hand: start the server with the vision file of the model, `--mmproj FILE` (`mmproj-BF16.gguf`, in the same Hugging Face repository as the model). Without it a request with an image gets 400 `unsupported_content` and everything else is as before.

- **Memory:** nothing changes until the first image comes: same expert slots, same VRAM. The encoder works inside the expert slots that the prefill borrows anyway and gives them back with it. Its kernels and pinned staging memory are created with the first image and stay until the server stops; the numbers are in `docs/reports/task_m11.3b_report.md`.
- **Follow-up questions** reuse the image's part of the session like any text, also after the session was parked or spilled. When a prompt has to be read again, the encoder's output of recent images is still in host memory (at most 64 MiB, about 8,000 image tokens), so they are not encoded again.
- **Not with `--concurrent`:** the server refuses to start with both options. It also refuses to start when the vision file does not fit the model or the server's image preprocessing, when the model uses the UD-IQ3_XXS kernels (the regular UD-IQ4_XS file and the abliterated AD-IQ4_XS file both work), and when `--prefill-chunk` is so small that the largest image does not fit into the borrowed memory; the message says which.
- **Cancelling** a request works between two images and between prefill chunks, not inside one image.

`maavo-server --fake --fake-images` tries out the server side without a model: images are checked, decoded, resized and counted, but nothing looks at them.

```
B64=$(base64 -w0 photo.jpg)
curl -s localhost:8081/v1/chat/completions -d @- <<EOF
{"messages":[{"role":"user","content":[{"type":"text","text":"What is this?"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,$B64"}}]}]}
EOF
curl -s localhost:8081/v1/messages -d @- <<EOF
{"max_tokens":50,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"$B64"}},{"type":"text","text":"What is this?"}]}]}
EOF
```

- **Where:** `/v1/chat/completions` (`image_url` as a string or an object with `url`), `/v1/messages` and `/v1/messages/count_tokens` (`image` blocks, also inside `tool_result`). `/v1/completions` takes no images. Images in Anthropic's `system` are refused.
- **Only inline base64 data.** The server never fetches a URL; `http:`, `https:`, `file:` and Anthropic's `url` and `file` sources get 400.
- **PNG and JPEG**, recognised from the bytes; the declared type is ignored. WebP, GIF and others get 400 naming the format. An animated PNG gives its default image.
- **Limits:** 50,000,000 pixels per image, sides at most 200:1, 16 images per request. The request body may have 256 MiB (unchanged): one 50-megapixel RGB PNG that does not compress is about 150 MB, about 200 MB as base64.
- **Pixels:** transparency is put on white. The EXIF orientation of a JPEG is applied; if the EXIF data is broken, the image stays as stored and `X-Maavo-Notes` says so. EXIF data in a PNG is ignored. **Colour profiles are ignored:** a photo in Display P3 or Adobe RGB is read as if it were sRGB, so its colours are slightly off.
- **Tokens:** an image is resized to 64 to 2,116 tokens, one per 32 x 32 pixels, and they count in `usage` and in `count_tokens`. `image_url.detail` has no effect (noted in `X-Maavo-Notes`).
- **Error codes** (OpenAI format): `invalid_image`, `too_many_images`, `unsupported_content`.
- **Log:** the timing line of a request with images ends with `images`, `image_bytes`, `image_pixels`, `image_tokens`, `image_wait_ms` (waiting for another image to be decoded), `image_decode_ms` and `image_resize_ms`. The engine adds `pf_encode_ms`, `pf_images_encoded` and `pf_image_tokens_encoded`: the images that this request really encoded. Image content is never logged.

`build/maavo-image decode IN OUT.ppm` shows an image as the server sees it before the resize; `build/maavo-image time 5 FILE...` measures decoding and resizing.

## Short follow-ups and repeated screenshots

A whole prefill run that fits one chunk of at most 1,024 tokens now borrows fewer expert slots when the smaller layout fits in fewer rows. This count includes any tokens replayed after restoring a checkpoint. The configured chunk size, checkpoint boundaries and staging capacity stay the same. A call that needs the image encoder still borrows the full block. The timing field `pf_scratch_bytes` reports the layout used for the call, excluding expert staging. It was timed with the headless and the monitors settings and the regular model, without a desktop running; the abliterated model was not timed ([report](reports/pi_short_workspace.md)).

To restore full borrowing, run `MAAVO_PF_SHORT_LEND=0 maavo restart`. This drops all sessions. The next start or restart without the variable, including one from the dashboard, returns to the default.

For a **trusted single-user server**, `MAAVO_IMAGE_REUSE=1 maavo restart` also caches successful CPU preprocessing. All clients of the process share this cache, including across sessions. A hit is visible in timing. It retains the exact base64 and normalized pixels in RAM until eviction or server exit, even if the request later fails or disconnects. The limit is 16 entries and 64 MiB of payload, separate from the engine's encoded rows. At the largest image sizes only two images fit, and later ones are processed again on every request. In the one measured chart a hit skipped 14 to 18 ms of CPU work, and no whole-session speedup was established ([report](reports/pi_image_reuse.md)). The default is off. When enabled, check `image_reuse_hits`, `image_reuse_ms` and `image_reuse_held_bytes`. Decode and resize times exclude hits.

`maavo start` refuses the switches when the server already runs in the requested mode; `maavo restart` applies them. A shell override applies to that launch only. Both switches accept 0 or 1. With a direct `systemd-run`, pass `--setenv=NAME=VALUE`.

## Prefix reuse

The production launcher enables `--prefix-reuse` with engine checkpoints. These also support MTP speculation. The server compares token IDs and restores a usable prefix before evaluating the suffix. In the timing log, compare `restore_lcp` (common prefix) with `restore_kept` (positions kept). The usage field `prompt_tokens_details.cached_tokens` reports the reuse visible to the client. A changed tool serialization or reasoning block can shorten the common prefix. Without engine checkpoints the live-state path in `src/models/qwen4/server/prefix_plan.cpp` is limited to plain decode.

## Log lines

One line per request on stderr: `[req N] POST /v1/chat/completions stream=1 prompt=P (reused R) gen=G finish=stop prefill=…ms decode=…ms total=…ms`. `decode` is the backend's own time from the end of prefill to the last token; the HTTP and JSON work is in `total` only. Tokens per second from these lines include the callback work (piece decoding, parsing, SSE write), so compare with `maavo-run`'s tok/s only after measuring that overhead.
