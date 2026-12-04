# Immutable Measurement Receipt Schema

Every completed optimization report must emit a canonical JSON receipt hashed with SHA-256:

- `receipt_version`: `"v2"`
- `timestamp_utc`: ISO-8601 timestamp
- `git_sha` & `git_dirty`: exact repository state
- `hardware`: GPU model, SM capability, VRAM, driver, CPU quota
- `software`: PyTorch, CUDA, Triton, Python versions
- `protocol_lock_hash`: hash of model, loss, dataset split, optimizer, effective batch size
- `baseline_a1_ms`: `{median, p95, iqr, n_steps}`
- `baseline_a2_ms`: `{median, p95, iqr, n_steps}`
- `aa_noise_pct` & `mde_pct`
- `candidate_ms`: `{median, p95, iqr, n_steps, warmup_s}`
- `gates`: `{G0, G1, G2, G3, G4}` booleans + details
- `verdict`: `ACCEPTED` | `INCONCLUSIVE` | `REJECTED_RULE_7`
- `receipt_sha256`: canonical SHA-256 digest of the payload
