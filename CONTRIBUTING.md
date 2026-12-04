# Contributing to ComputePilot V2

Thank you for contributing to ComputePilot V2! Please review the architectural contracts, code quality standards, and license hygiene rules below before opening a pull request.

---

## 1. Repository Layout

- `crates/` — Rust core workspace (`pilot-core`, `pilot-hardware`, `pilot-knowledge`, `pilot-runner`, `pilot-benchmark`, `pilot-validation`, `pilot-mcp`, `pilot-cli`).
- `python/` — Isolated PyTorch worker package (`computepilot_worker`) and Python test suite.
- `skills/` — Progressive-disclosure Agent Skills (`compute-pilot` router + 13 specialist skills).
- `schemas/` — Authoritative JSON Schemas (`workload`, `plan`, `benchmark`, `validation`, `evidence`).
- `policies/` — Safety and reproducibility policies (`default.toml`, `research-strict.toml`, `cpu-only.toml`).
- `profiles/` — Hardware architecture profiles (`profiles/hardware/`) and environment profiles (`profiles/environments/`).
- `integrations/` — Client configs for Codex, Antigravity, OpenCode, and Claude Code.
- `docs/` — Architecture, protocol, harness contract, numerical safety, and upstream audit documentation.

---

## 2. Local Verification Commands

Install the worker and its development dependencies using the [quickstart](README.md#build-and-inspect). Run these checks from the checkout with the same Python environment active.

```bash
# Rust formatting, linting, and tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Dependency license & advisory check (requires cargo-deny)
cargo deny check

# Python worker tests
python -m pytest python/tests
```

---

## 3. Non-Negotiable Contribution Rules

1. **License Hygiene (`DO-NOT-COPY`):**
   - ComputePilot V2 is licensed under **Apache-2.0**.
   - All new Rust dependencies must comply with `deny.toml` (`cargo deny check`).
   - Never copy code, skill text, or assets from repositories without an explicit OSI-approved license (specifically `ytfh44/gpu-optimize-skills`, which is marked `DO-NOT-COPY` in `docs/upstream-audit.md`).
2. **Default-Deny Safety Invariants:**
   - Never change `authorize_gpu`, `gpu_authorized_default`, or `allow_remote_execution` defaults to `true` in `policies/*.toml` or `profiles/environments/*.toml`.
   - Never weaken `disallow_shell_injection`, worker allowlists, secret redaction, or `protected_paths`.
3. **Empirical Integrity:**
   - Never fabricate benchmark speedups, commit SHAs, or gate verdicts.
   - Any optimization claim must follow `docs/benchmark-protocol.md` (baseline + A/A noise floor + interleaved `A->B->A->B` + G0–G5 validation) and conform to `schemas/*.schema.json`.
4. **Schema & Documentation Sync:**
   - Keep `schemas/*.schema.json`, Rust types, Python Pydantic models, and `docs/` synchronized whenever protocol fields change.
