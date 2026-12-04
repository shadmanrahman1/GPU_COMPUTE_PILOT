# Progressive-Disclosure Routing Matrix

Load specialist skills on demand rather than preloading all 13 skills.

## Phase-Based Loading

- **Phase 0 (Environment & Audit)**:
  - Always load `hardware-detection` when target GPU/runtime is unverified.
  - Pair with `inspect_project` + `query_knowledge`.
- **Phase 1 (Bottleneck Identification)**:
  - Unknown bottleneck -> `gpu-profiling`
  - Input starvation / worker stalls -> `data-pipeline`
  - Dispatch / sync / optimizer overhead -> `pytorch-performance`
  - OOM / memory ceiling -> `memory-optimization`
- **Phase 2 (Targeted Optimization)**:
  - Precision / Tensor Cores -> `mixed-precision`
  - Graph fusion / Inductor / CUDA Graphs -> `compiler-optimization`
  - Diffusion UNet/DiT/VAE/EMA -> `diffusion-training`
  - Rust orchestration/data-prep offload -> `rust-migration`
- **Phase 3 (Budget, Validation & Evidence)**:
  - Pre-trial GPU cost/time authorization -> `cloud-cost-optimization`
  - G0-G4 numerical & convergence checks -> `numerical-validation`
  - Clinical imaging (CT/MRI/Dice/HD95) -> `medical-image-validation`
  - A/A noise test & immutable receipt -> `benchmark-evidence`

## MCP Tool Mapping

| MCP Tool | Phase | Purpose |
| :--- | :--- | :--- |
| `detect_environment` | 0 | Collect GPU SM, VRAM, driver, CUDA, PyTorch, CPU, RAM |
| `inspect_project` | 0 | Read-only AST/config scan of existing training & optimizations |
| `query_knowledge` | 0-1 | Query hardware/framework compatibility rules & known pitfalls |
| `recommend_optimizations` | 1 | Rank safe candidates against detected hardware & audit |
| `plan_benchmark` | 2 | Lock scientific protocol, warmup/measured steps, budget cap |
| `run_benchmark` | 2-3 | Execute isolated baseline, A/A noise, and candidate trials |
| `validate_candidate` | 3 | Evaluate G0-G4 correctness gates against baseline |
| `manage_run` | 2-3 | Abort, roll back, or clean up running/failed trials |
| `compare_and_report` | 4 | Compute statistically valid speedup & emit immutable receipt |
