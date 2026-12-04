# Bottleneck Triage Decision Table

| Profiler Signature | Primary Regime | First Skill to Load |
| :--- | :--- | :--- |
| `enumerate(DataLoader)` > 15% of step time; GPU idle bubbles | Input / IO-bound | `data-pipeline` |
| Many short kernels (< 10 us); `cudaLaunchKernel` high on CPU | Host / dispatch-bound | `pytorch-performance`, `compiler-optimization` |
| `aten::mm` / `conv` / `scaled_dot_product_attention` in FP32 > 50% | Compute-bound | `mixed-precision` |
| Elementwise chains (`mul`, `add`, `LayerNorm`, `SiLU`) > 30% | Memory-bandwidth-bound | `compiler-optimization` |
| High `cudaStreamSynchronize` / `cudaMemcpyDtoH` inside step | Sync-bound | `pytorch-performance` |
| Peak VRAM near capacity forcing microbatch=1 | Memory-capacity-bound | `memory-optimization` |
