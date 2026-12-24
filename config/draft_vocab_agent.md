# draft_vocab_agent.i32

Token ids (little-endian int32), best first; the first V entries are the reduced MTP draft vocabulary (`--mtp-list`). 32,768 entries, sha256 5ec8dd6b43b2548d60a47559d515dd223a63dd5946bc35f410418804ca287b95.

- The first five are control tokens: `</think>`, `<tool_call>`, `</tool_call>`, `<|im_end|>`, `<think>` (248069, 248058, 248059, 248046, 248068). They are 1.1 to 1.5% of reply tokens, and the older list has no row for them.
- The rest are the first 32,763 entries of the list called `prior10` in `docs/reports/task_v7_report.md`: public text on the development machine and text the model wrote, plus a prior of total weight 10 proportional to 1 / (token id + 1000). The prior keeps everyday and mathematical words. Its weight was chosen with the replies to the 12 prompts in `bench/prompts`.
- Command: `scripts/bench/draft_vocab_rank.py --prior 10 --front 248069 248058 248059 248046 248068` with the sources and replies named in the report. This file was made from the stored `prior10` list, not by a new run.
- 25,593 ids are shared with `draft_vocab_corpus.i32`.
- Timing with `--mtp-request-rows 2048` against `draft_vocab_corpus.i32`: end of `docs/reports/task_v7_report.md`.
