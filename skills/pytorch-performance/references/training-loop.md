# High-ROI PyTorch Eager Loop Optimizations

| Optimization | Mechanism | Protocol Impact | Caveats |
| :--- | :--- | :--- | :--- |
| `zero_grad(set_to_none=True)` | Frees/skips memset on grad tensors | Equivalent math (ensure code handles `None` grads) | PyTorch >= 2.0 defaults to `True` |
| `AdamW(..., fused=True)` | Single multi-tensor CUDA kernel | Equivalent up to floating-point order | Requires CUDA tensors & PyTorch >= 2.0 |
| `AdamW(..., foreach=True)` | Batches tensor ops across params | Equivalent math, lower launch overhead | Slightly higher temporary memory |
| `non_blocking=True` | Overlaps H2D DMA copy with GPU work | Identical math | Only effective with `pin_memory=True` |
| `channels_last` (NHWC) | Matches Tensor Core conv layout | Identical math | Can add transpose overhead if custom ops force NCHW |
| `torch.inference_mode()` | Disables version counter & autograd | Identical forward math | Tensors cannot be saved for later autograd |
