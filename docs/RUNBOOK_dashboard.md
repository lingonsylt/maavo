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
| Live speed | Generated tokens over the last 2 seconds, summed over running requests. |
| Last request | (generated - 1) / decode time, as in the server's log line: the first token comes out of the prefill. |
| Prefill | Prompt tokens really processed (without the reused ones) / prefill time. The time the image encoder took is left out and shown on its own in the request's details. Dimmed under 512 tokens, where the fixed cost dominates. |
| Average, 24 hours | All tokens over all decode time, replies with at least 32 tokens only. Imported requests count. |
| Draft tokens accepted | Accepted / drafted tokens of the request. |
| Expert cache hits | Hits / selections of the trunk layers during decode. The cache counts a pass shortly after it ran, so the edges of a request are approximate. |

Imported requests have no engine build, and only the detailed numbers their log line had. The build of a live request is the git commit of the server binary; `-dirty` means it had local changes.

The graphs leave out replies under 32 tokens, and prefills under 512 processed tokens in "Prefill speed by prompt size". A request cancelled before its first token has no prefill speed, because part of its prompt was never processed.
Dashed lines in "Generation speed" mark the first request of another engine build or model. The three graphics card graphs only reach back 7 days, whatever the chosen range.

## Controls

- **Engine** opens start, stop, restart and the mode. The page runs `scripts/maavo.sh`, so its rules hold: headless mode is refused while a monitor is connected, and there is no "force" on the page.
- While a request runs, stop and restart ask a second time.
- **Cancel** stops one running request. Its client gets the text written so far, marked as cut off ("length" / "max_tokens"). An error would make most agents send the request again. An agent may still go on with its next step.
- The state in the header: off, starting, waiting for the graphics card (another job holds the GPU lock), loading, ready, working.
- The model choice appears when `config/setups.tsv` lists at least two models whose files are on the disk. Only models that were tested with the engine belong in that file. `scripts/maavo.sh models` prints the list.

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

Plain HTML, CSS and JavaScript in `dashboard/web`, built into the program. The graphs use uPlot 1.6.32 (`uplot.js`, `uplot.css`, unchanged from the npm package; MIT, `dashboard/uplot-LICENSE.txt`). Nothing is loaded from the internet.
