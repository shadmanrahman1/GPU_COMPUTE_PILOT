# Diagnosing Graph Breaks, Recompiles & CUDA Graphs

## Diagnostics

- Run short smoke test with:
  `TORCH_LOGS="graph_breaks,recompiles" python train.py`
- Common graph-break triggers:
  - `.item()`, `.tolist()`, `print(tensor)` inside `forward`
  - Third-party NumPy / SciPy / custom C++ ops mid-forward
  - Data-dependent Python `if tensor.sum() > 0:` branches

## CUDA Graph Constraints (`reduce-overhead`)

1. No CPU-GPU syncs inside captured region.
2. Input tensor shapes and memory addresses must remain compatible across replays (`torch.compiler.cudagraph_mark_step_begin()` between steps if outputs persist across iterations).
3. Avoid mutating tensors across steps without cloning or marking step boundaries.
