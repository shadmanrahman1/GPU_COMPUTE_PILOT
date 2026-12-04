# VRAM Fragmentation & Gradient Accumulation Parity

## Diagnosing Fragmentation

- Compare `torch.cuda.max_memory_allocated()` vs `torch.cuda.max_memory_reserved()`.
- A large gap with variable sequence/volume shapes indicates allocator block fragmentation.
- Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux CUDA, PyTorch >= 2.1) before process launch.

## Gradient Accumulation Parity Rules

1. Scale loss by `1.0 / grad_accum_steps` before `.backward()`, or divide accumulated grads before `.step()`.
2. Keep `optimizer.step()`, `scheduler.step()`, and `GradScaler.update()` at the end of the accumulation cycle only.
3. Under DDP, wrap intermediate microbatches with `model.no_sync()` to avoid redundant all-reduce communication.
4. **Warning**: `BatchNorm` running stats and per-microbatch normalization change if microbatch size changes; freeze/convert or preserve microbatch size.
