---
name: compute-pilot
description: Master router and protocol gatekeeper for ComputePilot V2 GPU optimization. Load first on any GPU performance, training speedup, memory reduction, profiling, or validation task to enforce the 8 Master Rules and progressively route to specialist skills and MCP tools.
---

# ComputePilot V2 Master Router

Load only the specialist skill(s) and references needed for the current phase. Never skip hardware probing, baseline measurement, budget authorization, or correctness gates.

## The 8 Master Rules (Non-Negotiable)

1. **Detect Hardware First**: Probe GPU architecture, VRAM, CUDA/ROCm, PyTorch, and CPU/RAM before recommending any technique.
2. **Inspect Read-Only First**: Inspect project code, configs, precision, dataloader, and existing optimizations read-only before proposing edits.
3. **Preserve Scientific Protocol**: Keep model architecture, loss definition, dataset splits, optimizer semantics, effective batch size, and training steps invariant unless explicitly authorized.
4. **Recommend Only Supported Techniques**: Propose only optimizations supported by detected hardware, driver, and runtime versions.
5. **No Speedup Claims Without Baseline & A/A Noise Check**: Measure a reproducible baseline and an A/A same-config noise floor before claiming any improvement.
6. **Verify GPU Authorization & Budget First**: Confirm user/policy authorization, cost cap, and wall-clock budget before launching any GPU trial.
7. **Immediate Fallback on G0-G4 Failure**: Revert or fall back immediately if any G0-G4 correctness gate fails; never trade validity for speed.
8. **Produce an Immutable Measurement Receipt**: Emit a signed/hashed receipt capturing hardware, environment, protocol lock, raw timings, A/A variance, and gate verdicts.

## Standard Execution Sequence

1. **Probe & Inspect**: Call `detect_environment` -> `inspect_project` -> `query_knowledge`.
2. **Plan & Authorize**: Call `recommend_optimizations` -> `plan_benchmark` (verify Rule 6 budget/auth).
3. **Baseline & Noise Floor**: Call `run_benchmark` for baseline + A/A repeatability check (`benchmark-evidence`).
4. **Execute & Validate Candidate**: Apply minimal change, run `run_benchmark` -> `validate_candidate` (G0-G4). On failure, trigger Rule 7 fallback via `manage_run`.
5. **Report & Seal**: Call `compare_and_report` to emit the immutable measurement receipt.

## Progressive-Disclosure Routing Table

| Task Signal / Symptom | Load Specialist Skill(s) | Primary ComputePilot MCP Tools |
| :--- | :--- | :--- |
| Unknown GPU, SM arch, driver, container limits | `hardware-detection` | `detect_environment` |
| High step time, Python overhead, sync stalls, optimizer | `pytorch-performance` | `inspect_project`, `recommend_optimizations` |
| Unclear bottleneck, low GPU util, kernel vs IO time | `gpu-profiling` | `inspect_project`, `run_benchmark` |
| FP16/BF16/TF32/FP8 autocast, GradScaler, overflow | `mixed-precision` | `detect_environment`, `recommend_optimizations`, `validate_candidate` |
| CUDA OOM, high peak VRAM, batch size limits | `memory-optimization` | `inspect_project`, `recommend_optimizations`, `validate_candidate` |
| Low GPU util with idle gaps, slow disk/CPU decode | `data-pipeline` | `inspect_project`, `run_benchmark` |
| `torch.compile`, Inductor, CUDA Graphs, graph breaks | `compiler-optimization` | `detect_environment`, `run_benchmark`, `validate_candidate` |
| UNet/DiT, SDPA/FlashAttention, VAE/latent caching, EMA | `diffusion-training` | `inspect_project`, `recommend_optimizations`, `validate_candidate` |
| NaN/Inf, tensor drift, loss divergence, G0-G4 checks | `numerical-validation` | `validate_candidate`, `manage_run` |
| 3D CT/MRI, Dice/HD95, HU scaling, clinical parity | `medical-image-validation` | `validate_candidate`, `compare_and_report` |
| GPU SKU choice, spot safety, $/step, budget caps | `cloud-cost-optimization` | `plan_benchmark`, `manage_run`, `compare_and_report` |
| A/A variance, warmup bias, speedup proof, receipt | `benchmark-evidence` | `plan_benchmark`, `run_benchmark`, `compare_and_report` |
| Rust crate hot-path migration, FFI/IPC parity | `rust-migration` | `inspect_project`, `validate_candidate` |

## References & Examples

- Rule enforcement details: `references/master-rules.md`
- Signal-to-skill-to-tool matrix: `references/routing-matrix.md`
- State machine illustration: `examples/orchestration_plan.py`
