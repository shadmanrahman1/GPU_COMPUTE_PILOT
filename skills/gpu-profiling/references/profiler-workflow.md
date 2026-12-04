# Bounded Profiling Workflow

## Timing vs Tracing

- **Throughput / Latency Measurement**:
  - Use `torch.cuda.synchronize()` at window boundaries + wall-clock, or `torch.cuda.Event(enable_timing=True)`.
  - Do NOT keep `torch.profiler` enabled during benchmark runs used for `compare_and_report` (profiler instrumentation adds host overhead).
- **Bottleneck Attribution (`torch.profiler`)**:
  - Recommended schedule: `wait=2, warmup=2, active=3, repeat=1`.
  - Capture `activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]`.
  - Sort summary tables by `self_cuda_time_total` and `self_cpu_time_total`.
  - Check `DataLoader#...` CPU self time vs total step time to quantify input stalls.
