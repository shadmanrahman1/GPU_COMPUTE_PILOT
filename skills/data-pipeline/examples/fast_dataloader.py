"""Hardware-aware PyTorch DataLoader builder with deterministic worker seeding."""

import os
import random


def deterministic_worker_init(worker_id: int) -> None:
    import torch  # type: ignore

    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(worker_seed)
    except ImportError:
        pass


def build_dataloader(dataset, batch_size: int, shuffle: bool, shm_free_mb: float | None = None, cpu_quota: int | None = None):
    import torch  # type: ignore
    from torch.utils.data import DataLoader  # type: ignore

    cpus = cpu_quota or (os.cpu_count() or 2)
    num_workers = min(4, max(0, cpus // 2))
    if shm_free_mb is not None and shm_free_mb < 512.0:
        num_workers = 0

    use_cuda = torch.cuda.is_available()
    kwargs = {
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "worker_init_fn": deterministic_worker_init if num_workers > 0 else None,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


if __name__ == "__main__":
    try:
        import torch  # type: ignore
        from torch.utils.data import TensorDataset  # type: ignore

        ds = TensorDataset(torch.randn(16, 8), torch.randint(0, 2, (16,)))
        loader = build_dataloader(ds, batch_size=4, shuffle=False, shm_free_mb=2048.0, cpu_quota=4)
        print("Batches:", len(loader), "workers:", loader.num_workers)
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
