# Selective Activation Checkpointing

- **Rule of Thumb**: Never checkpoint cheap ops or tiny layers; checkpoint memory-heavy repeated blocks (e.g., Transformer layers, 3D Conv encoder/decoder stages).
- **`use_reentrant=False` (Default Preferred)**:
  - Works cleanly with `torch.amp.autocast`, DDP/FSDP, and nested checkpoints.
  - Supports keyword arguments and unused tensor outputs without silent gradient drops.
- **RNG Determinism**: Keep `preserve_rng_state=True` whenever dropout or stochastic depth sits inside a checkpointed block so forward and recompute masks match identically.
- **Cost Trade-off**: Full checkpointing adds ~25-33% compute overhead; selective checkpointing targets ~10-15% overhead for 40-60% activation VRAM savings.
