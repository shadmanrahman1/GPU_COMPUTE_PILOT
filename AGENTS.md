# AGENTS.md — ComputePilot V2 Agent Instructions

This file governs AI coding and research agents operating inside the **ComputePilot V2** repository.

---

## 1. Project Identity & Architecture

ComputePilot V2 is a 5-layer GPU optimization, benchmarking, and scientific validation system:
1. **Agents:** Codex, Antigravity, OpenCode, Claude Code (no forked agent runtime).
2. **Interface:** Progressive-disclosure Skills (`skills/`), 9-tool MCP stdio server (`crates/pilot-mcp`), and full-parity CLI (`crates/pilot-cli`).
3. **Rust Core (`crates/`):** `pilot-core`, `pilot-hardware` (`nvml-wrapper` + `sysinfo`), `pilot-knowledge` (SQLite + FTS5 via `rusqlite`), `pilot-runner`, `pilot-benchmark`, `pilot-validation`.
4. **Python Worker (`python/computepilot_worker/`):** JSON/JSONL subprocess worker hosting Level 1 (`ZeroTouchCommandHarness`) and Level 2 (`WorkloadHarness`) PyTorch execution.
5. **Targets (`profiles/environments/`):** `local`, `wsl`, `colab` (export-import bundle), `kaggle` (export-import bundle), `modal` (opt-in remote, disabled by default).

See `docs/architecture.md` for full details.

---

## 2. Essential Commands

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets
cargo test --workspace
cargo deny check
pytest python/tests
```

---

## 3. Non-Negotiable Rules for Agents

1. **Load `skills/compute-pilot/SKILL.md` First** on GPU optimization/profiling/validation tasks, and follow its 8 Master Rules:
   - Detect hardware first; inspect read-only first; preserve scientific protocol; recommend only hardware-supported techniques; never claim speedup without baseline + A/A noise check; verify GPU authorization & budget first; trigger immediate fallback on G0–G4 failure; emit an immutable measurement receipt.
2. **Respect Protected Paths & Default-Deny Policies:**
   - Treat `eval/**`, `datasets/**`, `data/**`, `checkpoints/**`, `policies/**`, and `schemas/**` as protected when optimizing workloads.
   - Never flip `authorize_gpu` / `gpu_authorized_default` / `allow_remote_execution` defaults to `true`.
3. **Respect Validation Gate Semantics (`docs/numerical-safety.md`):**
   - G0–G3 without G4 = `provisional_candidate` only (never `accepted`/`validated`).
   - Thermal/SM clock drift beyond policy limits invalidates runs (`invalid_thermal_drift`).
   - Separate `torch.compile` `compile_time_sec` from steady-state step latency.
4. **License & Evidence Integrity (`docs/upstream-audit.md`):**
   - Never copy code or prose from `ytfh44/gpu-optimize-skills` (**DO-NOT-COPY**, unverified license).
   - Never fabricate commit SHAs, licenses, or benchmark numbers.
5. **Keep CLI & MCP Parity:**
   - The 9 consolidated MCP tools (`detect_environment`, `inspect_project`, `recommend_optimizations`, `plan_benchmark`, `run_benchmark`, `validate_candidate`, `compare_and_report`, `query_knowledge`, `manage_run`) must remain consistent with `pilot-cli`, `schemas/*.schema.json`, and `docs/`.
