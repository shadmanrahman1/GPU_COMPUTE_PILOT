# I/O & Preprocessing Bottlenecks

1. **Small-File Metadata Bottleneck**:
   - Thousands of small `.npy`/`.png`/`.nii.gz` files on network/FUSE storage stall random `__getitem__` reads.
   - Prefer contiguous formats (WebDataset tar shards, LMDB, Zarr, HDF5, or `mmap_mode='r'` for uncompressed `.npy`) when project allows storage pre-packing.
2. **Decode / Augment Placement**:
   - Heavy 3D affine/elastic CPU transforms or gzipped `.nii.gz` decompression can saturate CPU workers.
   - Offload deterministic tensor ops (normalization, random flips, intensity scaling) to GPU batches when bit-exact parity or G3/G4 equivalence is verified.
3. **Deterministic Worker Seeding**:
   - Always seed NumPy and Python `random` inside `worker_init_fn` using `torch.initial_seed() % 2**32`.
