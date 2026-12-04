---
name: memory-optimization
description: Reduce peak GPU VRAM usage and allocator fragmentation using selective activation checkpointing, gradient accumulation parity, expandable segments, and memory-efficient attention without breaking scientific equivalence.
---

# Memory Optimization

Fit larger batches or avoid OOM while preserving exact effective batch size and convergence semantics.

## When to Load

- `CUDA out of memory` errors or peak allocated VRAM > 90% of device capacity.
- Fragmentation causes OOM despite free reserved memory.

## Concrete Checklist

1. **Measure Peak Memory First**: Record `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` after `torch.cuda.reset_peak_memory_stats()`.
2. **Preserve Effective Batch Size (Rule 3)**: If shrinking per-GPU microbatch `B_micro`, adjust `grad_accum_steps` so `B_micro * grad_accum_steps * world_size` stays constant. Watch `BatchNorm` / group statistics if `B_micro` drops!
3. **Selective Activation Checkpointing**: Checkpoint only heavy transformer blocks or high-activation UNet stages using `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` rather than blindly wrapping the whole model.
4. **Allocator Fragmentation**: Evaluate `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (PyTorch >= 2.1 on CUDA) when reserved >> allocated.
5. **Memory-Efficient Attention / AMP**: Pair with `mixed-precision` (halves activation footprint) and SDPA (`enable_flash` / `enable_mem_efficient`) before CPU offloading.
6. **Avoid Anti-Patterns**: Do not insert `torch.cuda.empty_cache()` inside every training step.

## MCP Tool Mapping

- `detect_environment`: Check total VRAM and PyTorch version for `expandable_segments`.
- `inspect_project`: Audit existing gradient accumulation, `BatchNorm`, and checkpointing hooks.
- `run_benchmark` & `validate_candidate`: Verify reduced peak VRAM and G2/G3 gradient parity.

## Failure & Fallback Rules

- **Recompute overhead destroys throughput**: Reduce checkpointed layers (checkpoint only attention/MLP blocks with highest activation-to-FLOP ratio).
- **Model uses `BatchNorm` with tiny `B_micro`**: Do not shrink microbatch without SyncBatchNorm or explicit user approval (Rule 3 violation).
- **`use_reentrant=False` breaks custom autograd hook**: Verify RNG state (`preserve_rng_state=True`) or fall back to non-checkpointed baseline.

## References & Examples

- `references/activation-checkpointing.md`
- `references/vram-fragmentation.md`
- `examples/selective_checkpoint.py`
