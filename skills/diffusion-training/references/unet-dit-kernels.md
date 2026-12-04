# UNet & DiT Kernel Optimization

- **SDPA / FlashAttention**:
  - Replace manual `softmax((q @ k.T) / sqrt(d)) @ v` with `torch.nn.functional.scaled_dot_product_attention(q, k, v)`.
  - Requires `FP16` or `BF16` tensors on CUDA (SM >= 7.5/8.0) for Flash/Memory-Efficient backends; avoid non-contiguous masks that force the slow Math fallback.
- **Frozen Encoder Hygiene**:
  - Frozen VAEs/CLIP/T5 models still build autograd graphs if inputs carry gradients or `torch.no_grad()` is missing; always wrap frozen forward passes in `with torch.no_grad():`.
- **EMA Without Protocol Drift**:
  - Instead of changing EMA decay cadence, batch shadow updates using `torch._foreach_mul_` + `torch._foreach_add_` (or `torch._foreach_lerp_`) on GPU to avoid per-parameter Python loop overhead.
