# ComputePilot V2 agent integration

ComputePilot exposes nine MCP tools over stdio. Its [agent skills](../skills/compute-pilot/SKILL.md) guide clients through hardware discovery, read-only inspection, authorization, benchmarking, and validation.

## Set up a client

Follow the [quickstart](../README.md#quickstart) to build the `computepilot` binary and install the Python worker. Run the generator from the checkout and merge the output into your client's MCP configuration.

| Client | Generate configuration | Client guide |
| --- | --- | --- |
| Codex | `computepilot setup --agent codex` | [Codex](../integrations/codex/README.md) |
| Antigravity | `computepilot setup --agent antigravity` | [Antigravity](../integrations/antigravity/README.md) |
| OpenCode | `computepilot setup --agent opencode` | [OpenCode](../integrations/opencode/README.md) |
| Claude Code | `computepilot setup --agent claude-code` | [Claude Code](../integrations/claude-code/README.md) |

The generated config starts `computepilot mcp` using the current executable path. Launch the server from the checkout or keep the executable in its build location so it can discover the repository. Set `COMPUTEPILOT_PYTHON` in the client configuration if the worker uses an interpreter outside the checkout's `.venv`. GPU and remote execution default to disabled. Use the [policy files](../policies/) to review authorization, budget, and validation requirements.

## Skill routing

Agents should load **`skills/compute-pilot/SKILL.md`** first on any GPU performance, memory, profiling, or validation request. It enforces the **8 Master Rules** and routes selectively to the 13 specialist skills:

| Phase / Signal | Specialist Skill(s) | Consolidated MCP Tool(s) |
|---|---|---|
| Probe hardware, SM arch, container/WSL limits | `hardware-detection` | `detect_environment` |
| Static code/config/bottleneck inspection | `pytorch-performance`, `gpu-profiling` | `inspect_project`, `query_knowledge` |
| FP16/BF16/TF32 AMP & overflow checks | `mixed-precision` | `recommend_optimizations`, `validate_candidate` |
| CUDA OOM, activation checkpointing, VRAM | `memory-optimization` | `recommend_optimizations`, `validate_candidate` |
| Slow disk/CPU decode, idle GPU gaps | `data-pipeline` | `inspect_project`, `run_benchmark` |
| `torch.compile`, Inductor, CUDA Graphs | `compiler-optimization` | `run_benchmark`, `validate_candidate` |
| UNet/DiT, SDPA, latent caching, diffusion `(t, eps)` | `diffusion-training` | `recommend_optimizations`, `validate_candidate` |
| Budget caps, GPU SKU selection, ROI | `cloud-cost-optimization` | `plan_benchmark`, `manage_run` |
| Baseline, A/A noise floor, interleaved `A->B->A->B` | `benchmark-evidence` | `plan_benchmark`, `run_benchmark`, `compare_and_report` |
| G0–G5 checks, NaN/Inf, gradient parity | `numerical-validation` | `validate_candidate`, `manage_run` |
| 3D CT/MRI, DSC, HD95, ASSD, NSD clinical parity | `medical-image-validation` | `validate_candidate`, `compare_and_report` |
| Hot-path Rust migration with parity checks | `rust-migration` | `inspect_project`, `validate_candidate` |

---

## Agent workflow

1. **Probe & Inspect:** `detect_environment` -> `inspect_project` -> `query_knowledge`
2. **Plan & Authorize:** `recommend_optimizations` -> `plan_benchmark` (confirm `gpu_authorized` and budget caps)
3. **Measure Baseline & A/A Noise:** `run_benchmark` (`baseline` + `aa_noise` repeats)
4. **Benchmark & Validate Candidate:** `run_benchmark` (interleaved `A->B->A->B`) -> `validate_candidate` (G0–G4; trigger `manage_run` fallback on failure)
5. **Compare & Seal Receipt:** `compare_and_report` (verifies G5 speedup above A/A noise floor, separates `compile_time_sec`, computes ROI, writes immutable `evidence.schema.json` to SQLite+FTS5).
