# Task M13: web dashboard (live numbers, history, controls, graphs)

2026-12-22. Runbook: `docs/RUNBOOK_dashboard.md`.

## Built

- **Engine side** (`src/server/metrics.*`, small hooks in the prefill, `EngineBackend` and `api.cpp`):
  - `GET /metrics`: running requests with live progress, and the last 256 finished ones. Prefill progress is reported after every finished chunk.
  - `POST /cancel?id=N`: stops one running request. Its client gets the text written so far with finish reason `length`; the history records it as cancelled.
  - Both answer only programs on this PC (peer address, `Host` and `Origin` are checked).
  - Cost: per token one relaxed atomic add and one relaxed load; per request three short locks and two snapshots of the expert cache counters.
- **`maavo-dashboard`** (`src/dashboard/`, `dashboard/web/`): the page, a collector thread, SQLite history, sysfs sensors, an importer for old server logs, and the controls. The controls only run `scripts/maavo.sh`.
- **Page:** live speed with a graph of the last 5 minutes, the last request, the 24-hour average, context, graphics memory, temperature and power. Then nine history graphs with a common time range, the request list with details, and the engine dialog.
- **`scripts/maavo.sh`**: new `restart [mode]` and `state` (one line of JSON; tells "waiting for the GPU lock" from "running").
- **`scripts/dashboard.sh`**: install, tailnet address, import, status, uninstall.

## Speed check (exit criterion 4)

`scripts/bench/ab_dashboard.py`: the M13.1 build (`build_m131`) against the production build (`build_release`). Each round starts a fresh server of either build, order alternating. The new build runs its three sets with the dashboard off, running, and with one page open, order rotating. Greedy requests; outputs identical everywhere. Desktop mode, 5120 MiB reserve, 52 workgroups.

Six rounds ran. Round 0 is left out because the load average was 3.54 in one half (rule: discard above 3); other jobs were creating checkouts then. The other five had load averages of 1.56 to 2.73 and at least 8934 MiB available. Values are differences, with 95 % t intervals (n = 5).

| | Decode, short prompts (ms per token) | Decode after a 24K prompt (ms per token) | Prefill (ms per 1000 tokens) |
| --- | --- | --- | --- |
| New build − old build | +0.0049 (+0.06 %), [−0.0079, +0.0177] | +0.0071 (+0.07 %), [−0.0118, +0.0261] | +0.4560 (+0.09 %), [+0.1042, +0.8078] |
| Dashboard running − off | −0.0232 (−0.26 %), [−0.1937, +0.1474] | −0.0685 (−0.65 %), [−0.9444, +0.8073] | −3.0837 (−0.60 %), [−17.2538, +11.0864] |
| Page open − off | −0.0163 (−0.18 %), [−0.1967, +0.1641] | +0.0875 (+0.82 %), [−0.7567, +0.9316] | −0.4138 (−0.08 %), [−18.0248, +17.1971] |

- **Decode:** no measurable cost from the new build. **Prefill:** the interval excludes zero, at 0.09 %. Accepted.
- **Dashboard running or open:** no cost seen, but these intervals are wide. The three sets run in one server session, whose cache adapts from set to set. A cost of up to about 2 % for short prompts would not have been seen.
- With round 0 the build difference is +1.52 % [−0.1998, +0.4701] ms; that round's slow half was the overloaded one.
- The cancel check, the socket change and `/cancel` came after this run. They are covered by the before/after run of M6.13b (`docs/reports/task_m6.13b_report.md`).

## Review

An independent review found no severe defect. Fixed from it:
- a request cancelled during the prefill no longer gets a prefill speed (part of its prompt was never processed);
- a client that stops reading can no longer hold a server thread forever (Linux; the Windows socket code has the same weakness and is unchanged);
- `net_connect` keeps its timeout, so a frozen engine cannot freeze the dashboard;
- timers use the monotonic clock; samples that could not be written are tried again; sensors that appear late are found;
- a hidden page cannot keep a second connection; new requests no longer reset the request list;
- a request that failed while streaming is logged as `error`.

A second review, of the controls and graphs, found ten defects. All are fixed:
- `maavo restart` checked its arguments only after stopping the engine; now nothing stops before the checks pass;
- stop during a start could report success while the engine still came up;
- the Cancel button was rebuilt on every update, so clicks and keyboard focus could be lost;
- the check for a running request used the last poll; now the engine is asked at that moment, and if it does not say, the page asks for confirmation;
- the page could claim "no monitor is connected" before it knew;
- Cancel could stay blocked after an engine restart; a stopped or still waiting start could be shown as failed;
- the per-day graphs started in the middle of a day, skipped empty days, and counted prompts cancelled before they were processed;
- graphs over more than 3000 requests now say so; numbers are dimmed when the connection to the dashboard is lost.

## Checked

- GPU tests on the final code (`build_m131`): `gpu_quick`, `gpu_backend` and `gpu_scheduler` pass.
- `dash_` tests: 10 pass (cancel through the page's endpoint, refused cross-site requests, controls, graph data).
- The page was driven in headless Chromium against the fake engine: busy confirmation, restart, cancel, tooltips, request details; dark and light; phone and desktop width. The filled graphs in that check used invented data in a scratch copy of the history.
- Import of the production log: 1870 lines, 229 requests added, 0 failed; a second run added 0.

## Limits

- No model menu: one model setup is tested. It comes with M12.
- A cancelled agent request ends that request, not the agent: the agent may continue with its next step.
- The history of temperatures, power and memory starts when the dashboard was installed.
