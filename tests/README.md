# ComputePilot V2 End-to-End Integration Test Suite

This directory documents and supplements the Rust & Python verification suites for ComputePilot V2.

## Automated Suites

1. **Rust Workspace & CLI/MCP End-to-End Tests (`cargo test --workspace`)**
   - `crates/pilot-core/tests/core_tests.rs`: Policy default-deny, ROI modeling, secret redaction, AST inspection, and hardware-aware recommender invariants.
   - `crates/pilot-hardware/tests/hardware_tests.rs`: NVML/`nvidia-smi` parsing, CPU fallback, and deterministic environment fingerprinting.
   - `crates/pilot-knowledge/tests/knowledge_tests.rs`: SQLite WAL + FTS5 search, immutable SHA-256 verification, and environment drift invalidation.
   - `crates/pilot-runner/src/manager.rs`: Python worker discovery, timeouts, cancellation, secret redaction, and GPU default-deny checks.
   - `crates/pilot-benchmark/src/controller.rs`: A/A noise floor, interleaved `A -> B -> A -> B`, thermal drift invalidation, and report rendering.
   - `crates/pilot-validation/src/gates.rs`: G0–G5 numerical/scientific gates including `provisional_candidate` vs `accepted` vs `rejected`.
   - `crates/pilot-mcp/src/server.rs`: Direct RMCP tool router and handler unit tests.
   - `crates/pilot-cli/tests/e2e_cli_and_mcp.rs`: Full subprocess CLI pipeline (`doctor`, `detect`, `inspect`, `recommend`, `setup`, `plan`, `benchmark`, `validate`, `compare`, `report`, `knowledge`, `export`, `import`, GPU default-deny) and live newline-delimited JSON-RPC 2.0 `computepilot mcp` stdio roundtrip.

2. **Python Worker & Adapter Tests (`pytest python/tests`)**
   - Worker protocol, profiler, validator, Level 1 & Level 2 harnesses, Colab/Kaggle/Modal bundle adapters, and Track A isolation checks.

## Running Manually

Install the CPU worker and development dependencies using the [quickstart](../README.md#build-and-inspect). With the Python environment active, run the Rust and Python suites from the repository root.

```bash
bash tests/run_e2e.sh
```
