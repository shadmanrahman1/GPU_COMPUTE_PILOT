---
name: hardware-detection
description: Probe GPU compute capability, VRAM, driver, CUDA/ROCm, PyTorch/Triton versions, and host CPU/RAM/cgroup limits before recommending any GPU optimization.
---

# Hardware Detection

Enforces **Master Rule 1** and **Master Rule 4**: never assume GPU architecture, Tensor Core support, or container limits.

## When to Load

- At session start before any optimization recommendation.
- When switching machines, containers, cloud SKUs, or PyTorch/CUDA environments.

## Concrete Checklist

1. Run `detect_environment` first; inspect local probes only if `detect_environment` lacks a required detail.
2. Record GPU count, model, SM compute capability (e.g., `7.5`, `8.0`, `8.6`, `8.9`, `9.0`), total/free VRAM, and thermal/power state.
3. Verify software stack: NVIDIA driver, CUDA runtime vs compiled PyTorch CUDA, cuDNN, Triton, NCCL, and `torch.__version__`.
4. Check host constraints: CPU core quota (cgroups), NUMA nodes, system RAM, `/dev/shm` size, and storage type (NVMe vs network mount).
5. Map capabilities to hard eligibility gates (see `references/gpu-capabilities.md`).

## MCP Tool Mapping

- `detect_environment`: Primary hardware, driver, container, and library fingerprint.
- `query_knowledge`: Verify version-specific compiler/kernel support matrices.

## Failure & Fallback Rules

- **No CUDA/GPU visible**: Stop GPU benchmarking; report CPU-only environment and check `CUDA_VISIBLE_DEVICES` / driver status.
- **Driver/CUDA mismatch or missing Triton**: Disable `torch.compile` (Inductor) and custom Triton recommendations; fall back to eager PyTorch optimizations.
- **Low `/dev/shm` (< 2 GB in container)**: Restrict `num_workers` or disable shared-memory worker buffering to avoid SIGBUS crashes.

## References & Examples

- `references/gpu-capabilities.md`
- `references/runtime-probing.md`
- `examples/probe_hardware.py`
