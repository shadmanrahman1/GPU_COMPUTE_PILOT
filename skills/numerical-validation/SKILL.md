---
name: numerical-validation
description: Enforce ComputePilot G0-G4 correctness and numerical parity gates (smoke, finite checks, tensor/gradient drift, convergence trajectory, and task metric parity) with immediate fallback on failure.
---

# Numerical Validation (G0-G4)

Enforces **Master Rule 3** and **Master Rule 7**: speed without verified numerical and convergence equivalence is rejected immediately.

## When to Load

- After ANY optimization candidate is applied (AMP, TF32, `torch.compile`, checkpointing, custom kernel, dataloader change, or Rust offload).
- Whenever NaN, Inf, loss divergence, or metric regression appears.

## Concrete Checklist

1. **Deterministic Seeded Probe**: Fix Python, NumPy, and PyTorch/CUDA seeds and capture identical mini-batch inputs for G0-G2 comparison.
2. **Evaluate Gates Sequentially (G0 -> G4)**:
   - **G0 (Build & Smoke)**: Candidate compiles/imports cleanly and completes short forward+backward+step without runtime errors.
   - **G1 (Finite & Shape Integrity)**: Zero `NaN` or `Inf` in outputs, losses, gradients, and parameter updates; exact output/grad tensor shapes and dtypes.
   - **G2 (Numerical Parity)**: Single-step forward output, loss, and gradient norm match FP32/baseline within dtype-appropriate `rtol`/`atol` and cosine similarity >= threshold.
   - **G3 (Convergence Trajectory)**: Multi-step (e.g., 50-200 steps) loss curve, grad-norm envelope, and LR schedule track baseline within bounded drift without divergence or step-skipping spikes.
   - **G4 (Task Metric Parity)**: End-to-end validation metric (accuracy, Dice, FID/PSNR, BLEU/perplexity) satisfies domain tolerance (load `medical-image-validation` for clinical workloads).
3. **Log Gate Matrix**: Pass structured G0-G4 pass/fail evidence to `compare_and_report`.

## MCP Tool Mapping

- `validate_candidate`: Execute G0-G4 checks against stored baseline artifacts.
- `manage_run`: Immediately abort and roll back candidate if any gate fails.
- `compare_and_report`: Embed G0-G4 verdict into the immutable measurement receipt.

## Failure & Fallback Rules

- **Any G0, G1, G2, G3, or G4 failure**: Trigger **Rule 7 Immediate Fallback**—revert the candidate change, restore last known-good configuration, and record the failure reason in the receipt.
- **Borderline G2 drift in BF16/TF32**: Isolate sensitive layers (norms, losses, reductions) to FP32 and re-run G0-G4 from scratch.

## References & Examples

- `references/g0-g4-gates.md`
- `references/parity-tolerances.md`
- `examples/check_g0_g4_gates.py`
