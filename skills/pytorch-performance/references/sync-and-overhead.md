# Identifying Host-Device Synchronization & Launch Overhead

## Common Implicit Sync Traps

1. `loss.item()` or `float(loss)` every iteration forces the CPU to wait for the entire GPU queue to drain.
   - **Fix**: Accumulate `running_loss += loss.detach()` on GPU and call `.item()` only at logging intervals (`step % log_every == 0`).
2. `tensor.nonzero()`, boolean indexing (`x[mask]`), or `.cpu()` in forward/loss triggers dynamic CPU-GPU sync.
   - **Fix**: Keep masks fixed-shape (`torch.where`) where mathematically equivalent.
3. Unnecessary `torch.cuda.empty_cache()` every step destroys allocator caching and forces expensive CUDA driver calls.
   - **Fix**: Remove `empty_cache()` from training loops unless recovering from explicit phase transitions.
4. `cudnn.benchmark = True`:
   - **Use when** input spatial shapes are static; **disable** when batch/image shapes vary every step (re-benchmarking stalls).
