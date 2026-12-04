# Runtime & Container Probing Checklist

1. **PyTorch Build vs Driver**:
   - Check `torch.cuda.is_available()`, `torch.version.cuda`, `torch.backends.cudnn.version()`.
   - Verify `torch.cuda.is_bf16_supported(including_emulation=False)` on newer PyTorch, or check `major >= 8`.
2. **Container & Cgroup Limits** (critical for DataLoader & compile workers):
   - Read `/sys/fs/cgroup/cpu.max` (cgroup v2) or `cfs_quota_us` (v1) instead of `os.cpu_count()`, which reports host cores rather than container quota.
   - Check `df -h /dev/shm`; PyTorch multiprocessing DataLoader workers fail with `Bus error` if `/dev/shm` is the default 64 MB in Docker.
3. **Thermal & Clock Stability**:
   - Check `nvidia-smi --query-gpu=clocks_throttle_reasons.active,temperature.gpu,power.draw --format=csv`.
   - Active thermal or power throttling invalidates tight latency benchmarks.
