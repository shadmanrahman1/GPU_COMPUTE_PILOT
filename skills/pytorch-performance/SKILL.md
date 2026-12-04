---
name: pytorch-performance
description: Eliminate PyTorch training and inference overhead via low-risk eager-mode fixes such as zero_grad(set_to_none=True), fused optimizers, TF32, channels-last, non-blocking transfers, and sync removal.
---

# PyTorch Performance

Target high-ROI, protocol-preserving eager PyTorch improvements before heavy refactors.

## When to Load

- After `detect_environment` and `inspect_project` reveal naive PyTorch defaults.
- When GPU utilization drops between steps due to Python dispatch, optimizer loops, or CPU-GPU syncs.

## Concrete Checklist

1. **Zero Grad**: Replace `optimizer.zero_grad()` with `optimizer.zero_grad(set_to_none=True)`.
2. **Fused / Foreach Optimizer**: Enable `fused=True` (on CUDA for Adam/AdamW when supported) or `foreach=True` to collapse per-parameter kernel launches. Verify identical update semantics.
3. **Sync Removal**: Remove `.item()`, `.cpu()`, `.numpy()`, `print(loss)`, or `torch.cuda.synchronize()` from inside the inner step loop; log scalars asynchronously or every N steps.
4. **Non-Blocking H2D Transfers**: Use `tensor.to(device, non_blocking=True)` paired with `pin_memory=True` in the DataLoader.
5. **Memory Layout**: For conv-heavy 2D/3D vision models on Tensor Core GPUs, evaluate `torch.channels_last` / `torch.channels_last_3d` (verify operator support).
6. **TF32 Matmul/cuDNN** (SM >= 8.0 only): Evaluate `torch.set_float32_matmul_precision("high")` when pure FP32 is required, subject to G2/G3 numerical gates.
7. **Inference / Validation**: Enforce `model.eval()` and `with torch.inference_mode():` instead of `torch.no_grad()` where autograd views are unneeded.

## MCP Tool Mapping

- `inspect_project`: Detect existing `zero_grad`, optimizer flags, sync calls, and `channels_last`.
- `recommend_optimizations`: Rank safe eager optimizations for the detected PyTorch/GPU version.
- `run_benchmark` & `validate_candidate`: Measure step time and verify G0-G3 parity.

## Failure & Fallback Rules

- **`fused=True` unsupported** (older PyTorch, CPU tensors, or sparse grads): Fall back to `foreach=True`, then default optimizer.
- **`channels_last` shape/kernel error or slowdown**: Revert to contiguous NCHW/NCDHW immediately.
- **TF32 causes G2/G3 metric drift** (e.g., sensitive scientific regression): Restore `"highest"` precision.

## References & Examples

- `references/training-loop.md`
- `references/sync-and-overhead.md`
- `examples/optimized_step.py`
