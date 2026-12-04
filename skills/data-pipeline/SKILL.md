---
name: data-pipeline
description: Eliminate GPU starvation and input bottlenecks by tuning DataLoader workers, pinned memory, prefetching, shared memory safety, and CPU/GPU transform placement while preserving deterministic data splits.
---

# Data Pipeline Optimization

Fix input-bound training without altering dataset splits, sample order semantics, or augmentation distributions.

## When to Load

- `gpu-profiling` shows > 15% step time waiting on `DataLoader.__next__` or H2D copy.
- GPU utilization fluctuates with periodic idle valleys between iterations.

## Concrete Checklist

1. **Quantify Input Ceiling**: Time pure DataLoader iteration (`for batch in loader: pass`) vs full training step to isolate input cost.
2. **Pin & Overlap H2D**: Set `pin_memory=True` on CPU DataLoader paired with `.to(device, non_blocking=True)` in the training loop.
3. **Worker & Prefetch Tuning**:
   - Start with `num_workers = min(4..8, container_cpu_quota)`; avoid oversubscribing CPU cores.
   - Set `persistent_workers=True` when `num_workers > 0` to eliminate inter-epoch fork/spawn rebuilds.
   - Tune `prefetch_factor` (default 2 -> try 2..4) only if RAM and `/dev/shm` allow.
4. **Shared Memory & Thread Contention**:
   - Check `/dev/shm` free space before raising `num_workers` or `prefetch_factor`.
   - Set `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1` inside worker processes to prevent OpenMP thread thrashing across workers.
5. **Preserve Determinism & Splits (Rule 3)**: Seed `worker_init_fn` deterministically from `torch.initial_seed()` and never alter train/val/test split logic or augmentation probabilities.

## MCP Tool Mapping

- `detect_environment`: Inspect container CPU quota, system RAM, `/dev/shm`, and storage backend.
- `inspect_project`: Audit `DataLoader` arguments, dataset `__getitem__` I/O, and transforms.
- `run_benchmark` & `validate_candidate`: Verify reduced step time and identical epoch sample counts / split integrity.

## Failure & Fallback Rules

- **`SIGBUS` / `/dev/shm` exhausted**: Halve `num_workers` and `prefetch_factor`, or fall back to `num_workers=0` / `pin_memory=False`.
- **OOM in host RAM**: Lower `prefetch_factor` to 2 and disable in-memory caching of uncompressed raw datasets.
- **Throughput worsens with more workers**: Revert to lower `num_workers` (CPU contention or small-batch IPC overhead dominates).

## References & Examples

- `references/dataloader-tuning.md`
- `references/io-and-preprocessing.md`
- `examples/fast_dataloader.py`
