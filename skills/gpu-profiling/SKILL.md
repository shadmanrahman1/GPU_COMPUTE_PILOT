---
name: gpu-profiling
description: Profile PyTorch and CUDA workloads with minimal overhead using CUDA events and torch.profiler to classify compute-bound, memory-bound, input-bound, or host-overhead bottlenecks.
---

# GPU Profiling

Measure where wall-clock time actually goes before optimizing. Never guess the bottleneck.

## When to Load

- Before proposing targeted compute, memory, compiler, or dataloader changes when the dominant bottleneck is unknown.
- When observed speedup does not match expectations.

## Concrete Checklist

1. **Warmup First**: Exclude compilation, cuDNN autotune, and allocator warmup steps (minimum 3-10 steps) from timing windows.
2. **Accurate GPU Timing**: Wrap measured windows with `torch.cuda.synchronize()` before start/end or use `torch.cuda.Event(enable_timing=True)`—never rely on un-synchronized `time.perf_counter()` around async CUDA kernels.
3. **Bounded Profiler Window**: Run `torch.profiler.profile` with `schedule(wait=2, warmup=2, active=3, repeat=1)` on a small slice; never profile an entire epoch (profiler overhead skews timings).
4. **Classify Dominant Bottleneck**:
   - **Input-bound**: High DataLoader `__next__` / `aten::to` gap between GPU kernels.
   - **Host-bound**: Large gaps between tiny kernels (`cudaLaunchKernel` dominated).
   - **Compute-bound**: High SM/Tensor Core active time on GEMM/Conv/Attention.
   - **Memory-bandwidth-bound**: Elementwise/norm/transpose kernels dominating runtime.
5. **Route Next Skill**: Hand off to `data-pipeline`, `pytorch-performance`, `mixed-precision`, or `compiler-optimization` based on measured evidence.

## MCP Tool Mapping

- `inspect_project`: Locate training step boundaries and existing timers/profilers.
- `plan_benchmark`: Define exact warmup/active steps within budget.
- `run_benchmark`: Capture profiler summary / step breakdown in an isolated run.

## Failure & Fallback Rules

- **Profiler OOM or excessive trace size**: Disable `record_shapes`, `profile_memory`, or `with_stack`, and shrink `active` to 1-2 steps.
- **CPU-only / mock environment**: Record host wall-clock timings cleanly and mark GPU kernel metrics unavailable.

## References & Examples

- `references/profiler-workflow.md`
- `references/bottleneck-triage.md`
- `examples/profile_window.py`
