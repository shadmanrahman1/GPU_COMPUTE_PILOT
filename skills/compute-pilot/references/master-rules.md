# ComputePilot V2: The 8 Master Rules

| # | Rule | Hard Gate / Check | Violation Action |
| :--- | :--- | :--- | :--- |
| 1 | Detect hardware capability before recommending | `detect_environment` output present in context | Block optimization suggestions until probe completes |
| 2 | Inspect existing optimization state read-only first | `inspect_project` inventory of existing AMP, compile, checkpointing, workers | Do not edit files before read-only audit |
| 3 | Preserve scientific protocol | Protocol lock hash covers model, loss, splits, optimizer, LR schedule, effective batch, steps | Reject candidate that alters effective math without explicit user sign-off |
| 4 | Recommend only hardware/runtime-supported techniques | Capability check (e.g., SM >= 8.0 for BF16/TF32, SM >= 8.9 for FP8) | Filter unsupported techniques before planning |
| 5 | Never claim speedup without measured baseline & A/A noise check | Baseline + A/A runs with median, IQR, and MDE > noise floor | Mark speedup claim as unverified / invalid |
| 6 | Verify GPU authorization and budget before any GPU trial | Budget cap, max duration, and authorization flag checked in `plan_benchmark` | Halt before calling `run_benchmark` |
| 7 | Fallback immediately on G0-G4 correctness failure | `validate_candidate` status across G0..G4 | Abort candidate, restore last known-good state via `manage_run` |
| 8 | Produce an immutable measurement receipt | Receipt written by `compare_and_report` with env/git/protocol/metric hashes | Task incomplete until receipt is generated |
