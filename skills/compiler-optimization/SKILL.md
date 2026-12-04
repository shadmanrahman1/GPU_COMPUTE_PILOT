---
name: compiler-optimization
description: Safely apply torch.compile (Inductor), operator fusion, and CUDA Graphs while diagnosing graph breaks, dynamic-shape recompiles, warmup bias, and numerical parity failures.
---

# Compiler Optimization

Fuse memory-bound elementwise chains and reduce launch overhead via `torch.compile` without hiding compile costs or triggering recompile storms.

## When to Load

- `gpu-profiling` shows memory-bandwidth-bound elementwise/norm chains or high host kernel-launch overhead.
- PyTorch >= 2.0 on Linux with a verified C++ toolchain and compatible Triton (`hardware-detection`).

## Concrete Checklist

1. **Verify Runtime Eligibility**: Confirm PyTorch >= 2.0, Linux/supported OS, Triton availability, and SM >= 7.0 (best on SM >= 8.0).
2. **Audit Graph Breaks & Recompiles First**: Test with `TORCH_LOGS="graph_breaks,recompiles"` on a short 5-step smoke run before full benchmarking.
3. **Select Compile Mode Deliberately**:
   - Start with `torch.compile(model, mode="default")` (safe fusion, dynamic-friendly).
   - Try `mode="reduce-overhead"` (adds CUDA Graphs) only if input shapes and control flow are static.
   - Reserve `mode="max-autotune"` for long steady-state runs where compile warmup amortizes cleanly.
4. **Separate Compile Warmup from Steady-State Timing**: Run at least 3-5 warmup steps after compilation, AND log compile-time overhead separately in `benchmark-evidence` so total wall-clock ROI is honest.
5. **Handle Dynamic Shapes**: Use `dynamic=True` or `torch._dynamo.mark_dynamic` when batch/sequence lengths vary, or pad to bucketed shapes.
6. **Validate G0-G4**: Compiled graphs change floating-point reduction order; enforce `numerical-validation` G1-G3 checks.

## MCP Tool Mapping

- `detect_environment`: Check PyTorch, Triton, GCC/Clang, and GPU SM.
- `plan_benchmark`: Require separate compile-time + steady-state measurement windows.
- `run_benchmark` & `validate_candidate`: Measure net speedup and verify G0-G3 parity.

## Failure & Fallback Rules

- **Recompile storm (`> 8` recompiles) or dynamic control flow breaks**: Add `dynamic=True`, isolate pure tensor sub-modules (`model.backbone = torch.compile(model.backbone)`), or revert to eager mode.
- **CUDA Graph capture failure (`reduce-overhead`)**: Fall back to `mode="default"`.
- **Compile time > saved runtime for short jobs**: Reject `torch.compile` on net wall-clock ROI grounds.
- **Any G1-G3 failure**: Revert to eager PyTorch immediately (Rule 7).

## References & Examples

- `references/torch-compile.md`
- `references/graph-breaks-and-cudagraphs.md`
- `examples/compile_benchmark.py`
