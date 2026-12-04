---
name: rust-migration
description: Evaluate and execute migration of CPU-bound orchestration, data preprocessing, hashing, profiling parsers, and validation gates into Rust crates with strict FFI/IPC boundary discipline and Python-to-Rust parity tests.
---

# Rust Migration

Move CPU-bound orchestration, parsing, and deterministic verification into Rust (`crates/pilot-*`) ONLY when FFI/IPC overhead does not erase the gain, and never rewrite CUDA tensor math in pure Rust when PyTorch/Triton already saturates the GPU.

## When to Load

- `gpu-profiling` or host profiling reveals Python CPU bottlenecks in orchestration, trace parsing, dataset indexing, receipt hashing, or numerical validation outside PyTorch CUDA kernels.
- Migrating logic from `python/computepilot_worker` into `crates/pilot-*`.

## Concrete Checklist

1. **Profile Before Porting**: Confirm the target function is CPU/GIL-bound and runs frequently enough that Rust speedup > FFI/IPC serialization cost.
2. **Respect ComputePilot Crate Boundaries**:
   - `pilot-core`: protocol types, state machines, receipt schema
   - `pilot-hardware`: OS/NVML/cgroup probing
   - `pilot-benchmark`: statistics, A/A noise floor, timing aggregation
   - `pilot-validation`: G0-G4 gate evaluators
   - `pilot-knowledge` / `pilot-mcp` / `pilot-runner` / `pilot-cli`: knowledge query, MCP server, process runner, CLI
3. **Minimize Boundary Crossings**: Batch data across PyO3 / JSON-RPC / shared-memory boundaries rather than calling Rust inside tight per-element Python loops.
4. **Enforce Deterministic Parity**: Port Python reference behavior using golden test vectors; assert identical rounding, NaN handling (`total_cmp` / explicit `is_finite()`), and hash serialization (`G2` parity).
5. **Preserve Safety**: No `unsafe` FFI pointer dereferencing without explicit bounds/alignment checks and unit tests.

## MCP Tool Mapping

- `inspect_project`: Identify Python hot paths vs existing `crates/pilot-*` modules.
- `validate_candidate`: Verify identical outputs across Python reference and Rust crate on shared test vectors.
- `compare_and_report`: Benchmark end-to-end latency including FFI/IPC serialization.

## Failure & Fallback Rules

- **Serialization/IPC overhead exceeds Rust compute gain**: Keep the step batched in Python/NumPy or enlarge the chunk size at the FFI boundary.
- **Floating-point or edge-case divergence (`NaN`, empty slice, JSON key order)**: Block migration under Rule 7 until Rust unit tests match reference vectors identically.

## References & Examples

- `references/ffi-and-crate-boundaries.md`
- `references/safety-and-parity.md`
- `examples/parity_gate.rs`
