# Runbook: maavo-server

The server program of the Qwen4 engine: an OpenAI and an Anthropic interface to one model on one graphics card.

## Start and stop

```
maavo start                       # picks the settings from the monitors on the graphics card; `maavo start monitors` or `headless` chooses them
maavo status | logs | restart | stop
```

`maavo` is a link to `scripts/maavo.sh`. It runs `scripts/serve.sh` as the user service `maavo-server`: port 8081 on 127.0.0.1, 131344 positions, the most used experts in VRAM, speculative decoding, four conversations kept between requests. The server holds the GPU lock while it runs, so GPU tests and benchmarks wait. The log line `listening on` marks the end of the start. A restart drops all conversations.

By hand, with more options behind the build directory: `scripts/serve.sh build_release --host 0.0.0.0 --api-key KEY`. `maavo-server --help` lists all of them. There is no TLS: do not expose the server.

One run with another value than the server's own, until the next start:

| Variable | Option | Effect |
| --- | --- | --- |
| `MAAVO_SPEC_GATE=0 maavo restart` | `--spec-gate` | the drafts of a sampled request are not judged one by one; their number follows the measured acceptance |
| `MAAVO_SPEC_COPY=0` | `--spec-copy` | no drafts copied from the text. Another number is the length of the match that starts a copy (24) |
| `MAAVO_MISS_LANES=0` | `--miss-lanes` | all workgroups read the missing experts over the bus, and copies refill the cache |
| `MAAVO_HEAD=full` | `--head` | compute all 248,320 logits in every pass, not only those that a sketch of the output matrix cannot rule out ([report](reports/task_screened_head_report.md)) |
| `MAAVO_IMAGE_REUSE=1` | none | keep preprocessed images, see "Images" |

`maavo start` refuses them when the server already runs in the requested mode; `maavo restart` applies them.

## Models

`maavo models` lists the tested models (`config/setups.tsv`). `maavo start --model abliterated` starts the second one, `maavo start` the regular one, `maavo restart` keeps the one that runs. Only one fits in RAM at a time.

Each model names its engine, and each engine is a server program of its own ([new models](RUNBOOK_new_model.md)). This page describes the one of Qwen4. `maavo models --all` also lists models whose engine is correct but not fast yet, now Gemma 4 (`maavo start --model gemma4`): text only, one request at a time, no drafting, a context of 32768.

## Memory

With monitors, `maavo start` passes `--vram-room 3072`: the expert cache takes all VRAM but 3072 MiB and keeps it that way. It reads the driver's counter of the VRAM in use between two passes, and ten times a second when idle. When less is free, it gives back whole rows (67 MiB each) until the room is there again. When more has been free for 30 seconds, it takes rows again, 8 at a time. It never gives back the rows that the KV cache and the prefill may need, 48 per layer at 128K context. The log has a line for every change, and `cache_slots` in the timing line of a request is the number of experts per layer at its end.

Without the option (headless, or a driver without the counter) the cache keeps the size it got at the start, and `--cache-reserve` is what it left free then.

The experts lie in about 17 GB of pinned host memory. `maavo start` forbids the service to swap (`MemorySwapMax=0`): the driver stops the whole engine while a page comes back.

## Speculative decoding

The model's MTP block drafts up to three tokens per round, one pass verifies them. The text of a greedy request is that of plain decoding; the tokens of a sampled one have the same distribution. `--no-spec` turns it off, `--spec K` always takes K drafts (1 to 4).

- **How many drafts.** In a sampled request the confidence of the draft decides (`--spec-gate`): a draft is computed, and verified, when the drafts up to it are likely enough to be right. A greedy request takes the number with the most expected tokens per time, from the acceptance so far.
- **Copies.** When the last 24 tokens occurred before in the prompt or the reply, the round proposes those that followed them there (`--spec-copy`).
- **MTP block.** `--mtp-file` takes it from another file. `scripts/serve.sh` uses the updated one, `mtp-Qwen4-35B-A3B-Q4_K.gguf`, when it is there. The log says which one is used.
- **Vocabulary.** The draft can be one of 32,768 tokens: 30,720 from `config/draft_vocab_agent.i32` and 2,048 that follow the prompt (`--mtp-list`, `--mtp-vocab`, `--mtp-request-rows`).
- **Penalties.** A request with a penalty, or with `top_k` off or above 48, runs each step of a round as a launch of its own, which is slower. The log says so once.

## Conversations

With `--prefix-reuse --sessions 4` (as in production) a request only evaluates what its prompt does not share with an earlier one. One conversation lives in the engine. The others are parked in pinned host memory (`--park-mib`: 2 GiB with monitors, 4 GiB headless), and when that is full, in files below `~/.cache/maavo/park` (`--park-spill-gib`, 16 GiB). A request belongs to the conversation with the longest common prefix, or to the one in its `X-Maavo-Session` header.

The server compares token ids. A prefix can be taken up where a state was kept: at the end of a prompt or a reply, and every 2,048 positions of a long prompt. In the log, `restore_lcp` is the common prefix and `restore_kept` what was reused; the client sees it as `prompt_tokens_details.cached_tokens`. A tool list or a reasoning block that is written differently from one request to the next shortens the common prefix.

A prefill works in rows of the expert cache that it borrows while it runs (`pf_scratch_bytes`), as many as its longest chunk needs.

## Requests side by side

One request runs at a time, the others wait in the order of their arrival (`/health` shows `queued`). `--concurrent N` lets up to four share the passes. It is off by default because it takes VRAM from the expert cache and drafts nothing while requests share a pass. A sampled request then gets another text with every mixture of requests, unless `--sampled-alone` keeps it out of the shared passes.

## Build and checks

```
cmake -S . -B build_release -DCMAKE_BUILD_TYPE=Release -DMAAVO_GPU=ON -DMAAVO_REF_MARCH=znver4 -DMAAVO_ROCM=$HOME/.local/opt/rocm-sdk-7.13
scripts/build_run.sh cmake --build build_release -j4
```

With `-DMAAVO_GPU=OFF` the server has only its scripted backend. That is enough to check the protocol, without a model or a graphics card; its reply is one sentence, and its tokens are bytes:

```
build/cpu/maavo-server --fake --port 8082 &
curl -s localhost:8082/v1/models
curl -s localhost:8082/v1/chat/completions -d '{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}'
curl -sN localhost:8082/v1/messages -d '{"max_tokens":50,"stream":true,"messages":[{"role":"user","content":"hi"}]}'
```

`ctest -R server_api` runs the tests of the server. After a start with a model:

```
curl -s localhost:8081/health
curl -s localhost:8081/v1/chat/completions -d '{"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"enable_thinking":false,"max_tokens":16,"temperature":0}'
```

`maavo-run --model GGUF --exec window --prompt "..." --no-think --n 16` gives the same text for a greedy request.

## Limits

- **Context:** a prompt of `--ctx` tokens or more is refused (400 `context_length_exceeded`), and a reply ends with finish_reason `length` when the context is full.
- **Not supported**, refused with 400 `unsupported_parameter`: `n > 1`, `best_of > 1`, `logprobs`, `top_logprobs`, `logit_bias`, a `response_format` other than text, `echo`, `suffix`. Audio and video parts are refused too.
- **Cancelling:** a client that disconnects ends its request, also during a prefill: between two chunks of 4,096 tokens.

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

For a repeatable check with the installed Pi CLI, see [Pi follow-up measurements](reports/pi_short_workspace.md). Its isolated provider uses greedy tool calls and disables thinking. For a normal session:
1. Omit `temperature`, `top_p` and `top_k` to use the GGUF defaults. Test with `pi --provider maavo --model auto -p "..."`.
2. pi reads thinking from `reasoning_content` (what the server sends); if it expects another field name it will show no thinking. The server's `--thinking on|off` sets the default for requests that do not say.
3. Tool calls: the model's `<tool_call>` text is turned into `tool_calls` (non-streaming and streaming). A call that cannot be parsed comes back as content text and the log line ends with `MALFORMED-TOOL-CALL`.

## Endpoints

| Endpoint | Notes |
| --- | --- |
| `GET /v1/models`, `GET /health` | `/health` is never queued and needs no API key. |
| `GET /metrics?since=SEQ` | Numbers for `maavo-dashboard`: running requests with live progress, and those finished after sequence number SEQ (the last 256 are kept), and the `--profile` name the server was started with ("custom" without one). Never queued, no API key, no request text; answers only programs on this PC (403 for other hosts and for web pages). |
| `POST /cancel?id=N` | Stops running request N (the `id` in `/metrics`); its client gets the text written so far as a cut-off reply. Same access rule as `/metrics`. |
| `POST /v1/chat/completions` | messages, tools, tool_calls, streaming (SSE, `stream_options.include_usage`), `reasoning_content`, `max_tokens` / `max_completion_tokens`, `stop`. |
| `POST /v1/completions` | raw prompt (string, one-element array, or token ids), no template, output not interpreted, streaming. |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | Anthropic: system, text / tool_use / tool_result / thinking blocks, tools, streaming events (`message_start`, `ping`, `content_block_*`, `message_delta`, `message_stop`), `stop_sequences`, `thinking`. |

Options: `--api-key KEY` (checked as `Authorization: Bearer` or `x-api-key`), `--host` (127.0.0.1), `--max-tokens-cap N`, `--quiet`.

### Thinking control

The generation prompt ends with `<think>` (thinking on) or `<think></think>` (off). Order of precedence per request: `chat_template_kwargs.enable_thinking`, `enable_thinking`, `thinking.type` (`enabled`/`adaptive`/`disabled`), then `reasoning_effort` / `reasoning.effort` / `output_config.effort` (`none`→off, `minimal`/`low`→low, `medium`/`high`→high, `xhigh`), then the server default (`--thinking on|off`, default on for OpenAI-style requests, off for Anthropic requests). Conflicts (for example `enable_thinking:false` with `reasoning_effort:"high"`) are the template's own error, returned as 400. The reasoning goes to `reasoning_content` (OpenAI) or `thinking` blocks (Anthropic; their `signature` is empty: there is no signing key). `thinking.budget_tokens` is accepted but not enforced and is reported in `X-Maavo-Notes`.

### Tool calls

Tools are rendered by the Qwen4 template (`<tools>` block, call format `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`). Parameter values come back typed from the tool's JSON schema (`integer`, `number`, `boolean`, `object`, `array`; a parameter with no declared type, or one that does not parse as its type, stays a string). `tool_choice` `auto` and `none` work; `required` or a named function is refused with 400 (it cannot be enforced without constrained decoding). `parallel_tool_calls` and `disable_parallel_tool_use` are not enforced.

### Sampling

A parameter that the request leaves out takes the model file's value (`general.sampling.*`: temperature 1.0, `top_k` 20, `top_p` 0.95); with `--no-default-sampling` the request is greedy instead. A request is **greedy** when the temperature is 0 and no penalty is set. Otherwise it is sampled on the GPU (`src/core/sampling.h`):

| Parameter | Meaning |
| --- | --- |
| `temperature` | > 0 samples, 0 is greedy. |
| `top_k` | keep the k largest logits (ties at the boundary are kept); 0 or negative = off. |
| `top_p` | smallest set of the largest logits with mass >= top_p (ties kept); 1 = off. |
| `min_p` | keep tokens with probability >= min_p x the maximum; 0 = off. |
| `presence_penalty`, `frequency_penalty` | OpenAI/llama.cpp: `z -= count x frequency + (count > 0) x presence`. |
| `repeat_penalty` or `repetition_penalty` | llama.cpp: `z <= 0 ? z x p : z / p`; 1 (or 0) = off. |
| `repeat_last_n` or `penalty_last_n` | history window of the three penalties, default 64 (llama.cpp's default), -1 = prompt + output, 0 = off. The window includes the prompt tokens. |
| `seed` | integer in [0, 2^53). Absent: a random seed. The seed in use is reported in `maavo.seed` of JSON bodies. |

Order: penalties, temperature, top_k, top_p, min_p, then the draw. Invalid values (negative temperature, `top_p` > 1, a negative repeat penalty, a non-integer seed, ...) are refused with 400 `invalid_value`, never clamped.

The same prompt, parameters and seed give the same text, as long as the speculation options and `--concurrent` stay the same.

`--allow-greedy-fallback` only matters when the backend cannot sample (`--exec ops`, or an engine without a sampler): such a server answers a request for `temperature > 0` or a penalty with 400 `unsupported_sampling`; with the flag it runs greedily instead and the response says so (`X-Maavo-Notes` header, `maavo.notes` array in JSON bodies, a log line).

## Images

`maavo start` turns images on for both models: `config/setups.tsv` names the vision file. If that file is missing, the server starts without images and `maavo start` says so. By hand: start the server with the vision file of the model, `--mmproj FILE` (`mmproj-BF16.gguf`, in the same Hugging Face repository as the model). Without it a request with an image gets 400 `unsupported_content` and everything else is as before.

- **Memory:** nothing changes until the first image comes: same expert slots, same VRAM. The encoder works inside the expert slots that the prefill borrows anyway and gives them back with it. Its kernels and pinned staging memory are created with the first image and stay until the server stops; the numbers are in `docs/reports/task_m11.3b_report.md`.
- **Follow-up questions** reuse the image's part of the session like any text, also after the session was parked or spilled. When a prompt has to be read again, the encoder's output of recent images is still in host memory (at most 64 MiB, about 8,000 image tokens), so they are not encoded again.
- **Not with `--concurrent`:** the server refuses to start with both options. It also refuses to start when the vision file does not fit the model or the server's image preprocessing, and when `--prefill-chunk` is so small that the largest image does not fit into the borrowed memory; the message says which.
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

For a **trusted single-user server**, `MAAVO_IMAGE_REUSE=1 maavo restart` also keeps the result of the preprocessing. All clients share this cache, across conversations. It holds the exact base64 and the normalized pixels in RAM until they are evicted or the server ends, even if the request later fails or disconnects: at most 16 entries and 64 MiB, so only two images of the largest size. In the one measured chart a hit skipped 14 to 18 ms of CPU work, and no speedup of a whole session was established ([report](reports/pi_image_reuse.md)). The log has `image_reuse_hits`, `image_reuse_ms` and `image_reuse_held_bytes`; decode and resize times exclude hits.

`build/maavo-image decode IN OUT.ppm` shows an image as the server sees it before the resize; `build/maavo-image time 5 FILE...` measures decoding and resizing.

## Log lines

One line per request on stderr: `[req N] POST /v1/chat/completions stream=1 prompt=P (reused R) gen=G finish=stop prefill=…ms decode=…ms total=…ms`, then the timing fields of the engine. `decode` is the time from the end of the prefill to the last token, with the work per token (text, parsing, stream) in it; the rest of the HTTP and JSON work is in `total` only.
