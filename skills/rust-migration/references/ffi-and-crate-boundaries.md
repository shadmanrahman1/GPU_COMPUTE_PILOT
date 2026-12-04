# Rust Migration Boundaries & Anti-Patterns

## Good Candidates for Rust

- Hardware/cgroup/NVML probing (`pilot-hardware`)
- Trace/profiler JSON parsing, step statistics, A/A noise math, receipt SHA-256 (`pilot-benchmark`)
- G0-G4 gate evaluation and policy enforcement (`pilot-validation`, `pilot-core`)
- High-throughput dataset manifest indexing, deterministic sharding, or binary packing

## Bad Candidates for Rust

- Standard PyTorch forward/backward tensor ops (already C++/CUDA/Triton)
- Per-scalar Python->Rust calls inside a loop (PyO3/IPC call overhead dominates)

## Boundary Rule

Design coarse-grained APIs: pass a full batch/slice (`&[f64]` or JSON summary) once per step/trial rather than per-element calls.
