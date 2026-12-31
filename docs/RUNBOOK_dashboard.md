# Runbook: maavo-dashboard (task M13)

A small web page with the numbers of the running `maavo-server`, their history as graphs, and buttons to start and stop the engine. It runs as the user service `maavo-dashboard`, separate from the engine, and starts at boot.

```
scripts/dashboard.sh install      # build (CPU only, build_dashboard/), copy to ~/.local/bin, start now and at boot. Repeat after a change.
scripts/dashboard.sh tailnet      # HTTPS on the tailnet, port 8444 (kept by Tailscale across reboots)
scripts/dashboard.sh import       # add the requests in maavo-server's log; safe to repeat
scripts/dashboard.sh status | logs | uninstall
```

- **Addresses:** `http://127.0.0.1:8090` on this PC, `https://<this PC's tailnet name>:8444` from the tailnet.
- **History:** `~/.local/share/maavo/dashboard.db` (SQLite). Table `requests` is kept for good, `samples` (every 10 s) for 7 days.
- **Needs** SQLite's development files at build time. Without them CMake leaves the dashboard out and says so.

## What the numbers mean

| Number | Definition |
| --- | --- |
| The large number | Generated tokens over the last 2 seconds, summed over running requests. |
| Tok/s of a request | (generated - 1) / decode time, as in the server's log line: the first token comes out of the prefill. Dimmed for replies under 32 tokens. |
| Reading speed | Prompt tokens really processed (without the reused ones) / prefill time. The time the image encoder took is left out and shown on its own in the request's details. Marked "few tokens" under 512 tokens, where the fixed cost dominates. |
| First token after | Total time without the decode time. |
| Context | Prompt and reply of the running (or last) request: reused, read and written tokens. With the engine off, the limit is the one this browser saw during that request; if it saw none, only the split is shown. |
| 24-hour averages | A table by model (with its quantization) and profile, like the medians under "Writing speed"; below each number, how many replies count of all requests. Each is all tokens over all decode time, replies with at least 32 tokens only. Imported requests count. |
| Draft tokens accepted | Accepted / drafted tokens of the request. |
| Expert cache hits | Hits / selections of the trunk layers during decode. The cache counts a pass shortly after it ran, so the edges of a request are approximate. |

Imported requests have no engine build, and only the detailed numbers their log line had. The build of a live request is the git commit of the server binary; `-dirty` means it had local changes.

The graphs leave out replies under 32 tokens, and prefills under 512 processed tokens in "Reading prompts". A request cancelled before its first token has no reading speed, because part of its prompt was never processed.
Speeds are never averaged over different models or profiles. In the graphs the colour of a mark is the model and its shape the profile: a dot for Monitors, a ring for Headless, a cross for neither or not known.
The engine reports its profile in `/metrics` (`--profile`, given by `scripts/maavo.sh`). "Other settings" is an engine started without the launcher, "Profile not recorded" a request from before 2026-12-23 that no log explains. `import` also fills in the profile of requests that are already in the history: from the server's `profile` line, or in older logs from its workgroups (52: Monitors, 60: Headless).
A **run** is a series of requests of one model, one profile and one engine build without a pause of more than 10 minutes. "Writing speed" and the request list are grouped by run; a dashed line marks a new engine build. A click on a dot opens its request in the list.
The time range belongs to the three speed graphs. The graphics card graph always shows 24 hours, with a bar for each time the engine ran (filled: Monitors, outlined: Headless, dark: others) and the average memory use per profile while it ran. Its hotspot and power averages cover all 24 hours, because they depend on the work more than on the profile. "Tokens per day" shows the last 30 days. (Samples are kept for 7 days; `/api/graphs?part=samples&hours=168` returns them.)

## Controls

- The panel at the top shows the state, the model and the profile (the launcher's mode), and has start, stop and restart. Choosing another model or profile while the engine runs asks before it restarts. Untouched, the profile follows the monitors at a start and stays as it is at a restart. The page runs `scripts/maavo.sh`, so its rules hold: headless mode is refused while a monitor is connected, and there is no "force" on the page.
- While a request runs, stop and restart ask a second time.
- **Cancel request** stops one running request, after a second click. Its client gets the text written so far, marked as cut off ("length" / "max_tokens"). An error would make most agents send the request again. An agent may still go on with its next step.
- The states: off, starting, waiting (another job holds the GPU lock), loading, ready, preparing, reading, writing, stopping, did not start (with what the launcher printed).
- The model choice lists the models of `config/setups.tsv` whose files are on the disk. The first two have a colour of their own (`m1`, `m2` in `style.css`), others are grey. Only tested models belong in that file; those marked `hidden` there are left out, unless one is running. `scripts/maavo.sh models` prints the list.

## Agents (MCP)

The dashboard is also an MCP server, so agents can control the engine: `http://127.0.0.1:8090/mcp` (Streamable HTTP, no login).

| Tool | What it does |
| --- | --- |
| `engine_status` | State, model, profile, monitors, the models it can load, requests, last use, writing speed of the last 24 hours |
| `engine_start` | Starts the engine or switches it (`model`, `profile`: `auto`, `monitors`, `headless`). What is not given stays as it is; nothing happens when it already runs like that |
| `engine_restart` | Restarts with the same model and profile, or the given ones |
| `engine_stop` | Stops it |

- **In use:** stop, restart and switch are refused while a request runs or waits, and for 10 minutes after the last one, because an agent between two steps has no running request. `interrupt: true` overrides it; the tools tell agents to do that only when the user asked. A `maavo stop` in a terminal has no such check.
- **Waiting:** start and restart answer when the engine is ready, or after 45 s with "Not ready yet"; the start then goes on by itself. In the state `waiting` another job holds the GPU lock. The engine takes the lock as soon as it is free, also between two parts of a test batch; `engine_stop` withdraws the start.
- **Rules:** those of the launcher. Headless is refused while a monitor is connected, and there is no "force".
- **Access:** programs on this PC only. The tailnet address and web pages get 403.
- **Who did it:** `journalctl --user -u maavo-dashboard | grep mcp:`

To connect a client, use the appropriate command or configuration entry below.

```
claude mcp add --transport http --scope user maavo http://127.0.0.1:8090/mcp
codex mcp add maavo --url http://127.0.0.1:8090/mcp
~/.pi/agent/mcp.json:  "maavo": { "url": "http://127.0.0.1:8090/mcp" }
```

It speaks the protocol revisions 2025-03-26, 2025-06-18 and 2025-11-25, not the stateless 2026-07-28.

## How it asks

The dashboard polls `GET /metrics` on port 8081: every 5 s with no page open, every second with one, twice a second while a request runs. A page in a hidden browser tab disconnects.
A request that finishes in the last seconds before the engine stops can miss the history; `import` adds it from the log.
While a page is open and no request runs, it also asks `scripts/maavo.sh state` (every 2 s while the engine is off, every 30 s otherwise).

## Trying it without the engine

```
build_dashboard/maavo-server --fake-slow --port 18081 &
build_dashboard/maavo-dashboard --db /tmp/dash.db --port 18090 --engine-port 18081 --web dashboard/web
```
`--web` reads the page from disk, so edits show on reload. Tests: `build_dashboard/maavo_tests dash_`.

## Access

- The program listens on 127.0.0.1 only; Tailscale adds the HTTPS address. Every device on the tailnet can see the page and use the buttons, without a login.
- Requests under any other host name are refused (`--allow-host` adds one), and no cross-origin header is sent, so other web sites cannot read it.
- `POST /api/control` also needs the page's own `Origin` and a JSON body, which a page of another site cannot send.
- The engine's `/metrics` and `/cancel` answer only programs on this PC.

## Parts

Plain HTML, CSS and JavaScript in `dashboard/web`, built into the program. `charts.js` draws the graphs as SVG, `app.js` does the rest. The page is black only, for OLED screens. The font is Archivo (`archivo.woff2`, the Latin part of the Google Fonts version; SIL Open Font License, `dashboard/archivo-OFL.txt`). Nothing is loaded from the internet.
