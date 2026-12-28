# expert_profile_iq4xs.bin

How often each expert was used on the 42K-token corpus of task M2.3 (`docs/reports/task_m2.3_report.md`). The engine fills its expert cache from it at start
(`--cache-profile`); without it the slots fill on demand. `scripts/serve.sh` uses it for both models. It was made on the regular model, UD-IQ4_XS.
The release package does not include it.
