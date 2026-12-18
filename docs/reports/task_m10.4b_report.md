# M10.4b scheduler lifetime and page exhaustion

Base `42612d0`. Concurrency stays opt-in. No kernel or serving-default changes.

## Findings and changes

- C4 reproduced by inspection. A zero-row pass could publish a stack job and then read it again. The scheduler now holds callers at the wait mutex condition until the step's candidate lists have unwound, then publishes retired jobs together. Promotion uses surviving jobs. Failed finalization leaves the job in the active set for error completion, which bypasses catch-up, checkpointing and timing collection.
- I3 startup initializes the slot bitmap before configuration. Health and description use a startup capacity snapshot. Dynamic page usage is sampled on the scheduler thread. Admission respects the active limit and defers requests matching a decoding session.
- A shared pass debits one page budget using the actual missing trunk pages for each run. Rollback can leave pages allocated, and MTP pages grow separately. The engine validates all logical context bounds and total demand before allocation. Failed page setup returns newly claimed pages and marks affected tables for refresh. Store checks capacity before replacing a slot and releases partial allocations on error.
- A full hidden log forces exact catch-up on the primary. A secondary waits for promotion. Missing rows raise an error instead of repeating a hidden state. This can delay a decoder. Sampled speculation retains the existing M10.4 realization rules.

## Validation

Release build with the user ROCm SDK, `nice -n 19 ionice -c 3`, two jobs and a MemAvailable guard. Both `maavo_tests` and `maavo_gpu_tests` linked. Offline HIP compilation emitted warnings. No warnings in the edited host translation units. `build_m104b/maavo_tests '^srv_'` passed 25 of 25, including both new CPU tests for deferred publication, rejected incomplete logs and cumulative page reservations. `git diff --check` passed.

No GPU execution, timing or parity result here. The CPU tests exercise helpers. The scheduler and engine integration checks below require the IQ2 model. Run from the repository root with the server stopped. Treat SKIPPED as unavailable. The timeout bounds the injected-failure hang regression.

```sh
scripts/gpu_run.sh timeout 300s build_m104b/maavo_gpu_tests '^sched_resource_boundaries,^sched_logical_context'
scripts/gpu_run.sh build_m104b/maavo_gpu_tests '^sched_concurrent_exact,^sched_agents4_full,^sched_extend_catchup_exact,^window_ms_exact_quick'
```

The first command checks failed configuration, simultaneous first-token stops, catch-up failure notification, greedy solo equality with a one-row log, two secondaries at position 1024 with only 11 free pages, retry after rejection and a 1025-position logical limit. The second covers existing greedy, sampled, cancellation, draft-state and window parity cases. Device allocation and upload faults during page setup were not injected.

## Integration

Integrated on main with M6.10. The Linux release build passed all six scheduler tests, including the resource-boundary and logical-context regressions, and `window_ms_exact_quick`. Both scheduler CPU regressions passed. The full suite passed 20/20 with no skips. See `bench/results/m6.10/scheduler.log`, `ctest1.log` and `ctest2.log`. The injected catch-up failure completed both affected requests with errors. No device allocation or upload fault injection, HTTP load measurement or concurrency speed claim. The opt-in default is unchanged.
