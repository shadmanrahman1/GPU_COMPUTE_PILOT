# DataLoader Tuning Matrix

| Parameter | Recommended Starting Point | Watch Out For |
| :--- | :--- | :--- |
| `num_workers` | `min(8, max(2, cpu_quota // 2))` | Exceeding cgroup CPU quota causes thrashing; >8 rarely helps single GPU |
| `pin_memory` | `True` (when CUDA is active) | Consumes page-locked host RAM; disable if host RAM is tight |
| `persistent_workers` | `True` (when `num_workers > 0`) | Keeps worker memory alive between train/val loaders |
| `prefetch_factor` | `2` (test `3` or `4` if I/O jittery) | Multiplies host RAM & `/dev/shm` usage by `num_workers * prefetch_factor` |
| `drop_last` | Preserve existing protocol setting! | Changing `drop_last` alters steps/epoch (Rule 3 violation if unapproved) |
