# ComputePilot V2 — Numerical & Scientific Safety Gates (G0–G5)

ComputePilot V2 never trades scientific validity for speed. Every optimization candidate is evaluated sequentially across gates **G0 through G5** (`schemas/validation.schema.json`).

---

## 1. Gate Summary

| Gate | Name | Scope | Default Outcome on Failure |
|---|---|---|---|
| **G0** | Compile & Functional Smoke | Build, import, `torch.compile` graph capture, >= 1 train/eval step completes with valid shapes | `rejected` — abort & revert |
| **G1** | Forward Numerical Parity & Finite Check | Zero NaN/Inf across outputs/losses/weights + single-step forward cosine sim & rel L2 within regime tolerance | `rejected` — immediate fallback |
| **G2** | Backward Gradient Parity & Stability | Zero NaN/Inf in gradients, gradient cosine sim & rel L2 vs baseline, grad-norm spike guard | `rejected` — isolate op to FP32 or revert |
| **G3** | Short-Horizon Convergence | N-step optimizer loss trajectory matches baseline within `max_loss_drift_pct` without `GradScaler` collapse | `rejected` — revert optimization |
| **G4** | Scientific / Medical Domain Validation | Domain metric parity (`DSC`, `HD95`, `ASSD`, `NSD`, `FID`, patient count, zero NaN slices) | `rejected` if failed; **`provisional_candidate`** if G0–G3 pass without G4 |
| **G5** | Meaningful Speedup Above Noise Floor | Steady-state speedup > `MDE` above A/A noise floor, no `invalid_thermal_drift`, compile time amortized | `rejected` as speedup claim (not promoted) |

---

## 2. Detailed Gate Definitions

### G0 — Compile / Functional Smoke Gate
- **Checks:**
  1. Model and optimizer construct cleanly under the candidate technique.
  2. Any compiler pass (`torch.compile`, Inductor, CUDA Graph capture) succeeds without fatal runtime errors.
  3. At least 1 full forward + backward + optimizer step completes with expected output tensor shapes and dtypes.

### G1 — Forward Parity & Finite Invariant Gate
- **Finite Invariant:** `torch.isfinite` must hold for 100% of forward outputs, scalar loss, and updated parameters (`nan_count == 0`, `inf_count == 0`).
- **Forward Parity Metrics (deterministic single batch via `get_fixed_batch`, with fixed `(t, eps)` for diffusion):**
  - Cosine similarity: $\cos(y_{\text{cand}}, y_{\text{base}})$
  - Relative L2 error: $\frac{\|y_{\text{cand}} - y_{\text{base}}\|_2}{\max(\|y_{\text{base}}\|_2, \epsilon)}$
- **Reference Regime Tolerances (`skills/numerical-validation/references/parity-tolerances.md`):**

| Candidate Regime vs FP32 Baseline | Max Forward Rel-L2 | Max 1-Step Loss Delta | Min Cosine Similarity |
|---|---|---|---|
| Eager refactor / DataLoader / Fused AdamW | `<= 1e-5` | `<= 1e-5` | `>= 0.99999` |
| `torch.compile` (FP32) | `<= 1e-4` | `<= 1e-4` | `>= 0.9999` |
| TF32 (`SM >= 8.0`) | `<= 5e-3` | `<= 5e-3` | `>= 0.999` |
| FP16 AMP | `<= 1e-2` | `<= 1e-2` | `>= 0.995` |
| BF16 AMP | `<= 2e-2` | `<= 2e-2` | `>= 0.99` |

### G2 — Backward Gradient Parity & Grad-Norm Spike Guard
- **Checks:** Executed on the exact same `seed_everything(seed)` state and fixed batch as baseline:
  1. Every parameter gradient tensor satisfies `torch.isfinite(grad).all()`.
  2. Global flattened gradient cosine similarity meets precision-regime threshold (`>= 0.999` for FP32/`torch.compile`/TF32, `>= 0.99` for FP16/BF16 AMP) and gradient relative L2 error is within tolerance.
  3. **Grad-Norm Spike Guard:** Global gradient L2 norm ratio $\|g_{\text{cand}}\|_2 / \max(\|g_{\text{base}}\|_2, \epsilon)$ must stay bounded (no gradient explosion or sudden `GradScaler` scale collapse to zero).

### G3 — Short-Horizon Optimizer Convergence
- **Checks:** Run $N$ deterministic training steps (e.g., 10–50 steps) with identical batch sequence, learning rate schedule, and seed:
  1. Loss stays finite at every step.
  2. Final / windowed loss drift relative to baseline obeys `scientific_tolerances.max_loss_drift_pct` in `schemas/workload.schema.json`.
  3. No monotonic divergence or stalled `GradScaler` updates.

### G4 — Scientific & Medical Domain Validation (`ProvisionalCandidate` Rule)
- **Checks (via `WorkloadHarness.evaluate_scientific`):**
  - **3D/2D Medical Segmentation (`segmentation_unet`):**
    - **DSC** (Dice Similarity Coefficient): drop `<= max_dsc_drop` (typical clinical guardrail: mean Dice delta `>= -0.002`, per-class/small-lesion Dice delta `>= -0.005`).
    - **HD95** (95th-percentile Hausdorff Distance, mm): increase `<= max_hd95_increase` (no statistically significant regression).
    - **ASSD** (Average Symmetric Surface Distance, mm): no significant regression beyond baseline tolerance.
    - **NSD** (Normalized Surface Dice at domain tolerance $\tau$): parity maintained within tolerance.
    - Zero `NaN` slices and exact sample/patient count match.
  - **Generative / Diffusion (`vanilla_ddpm`, `conditional_ddpm`):**
    - **FID** (Fréchet Inception Distance) increase `<= max_fid_increase` and/or task-specific perceptual/reconstruction parity.

> **Critical Verdict Rule (`provisional_candidate`):**  
> Passing **G0–G3 alone** (for instance, when `evaluate_scientific` is not implemented or G4 is `skipped` / `not_evaluated`) yields **`overall_status = "provisional_candidate"`** (and `evidence.status = "provisional"`). A candidate is **never** promoted to `"accepted"` / `"validated"` without passing **G4** (when scientific validation applies) and **G5**.

### G5 — Meaningful End-to-End Speedup Above A/A Noise Floor
- **Checks:**
  1. Candidate and baseline runs completed without `status = "invalid_thermal_drift"`.
  2. A/A noise CV satisfies `aa_noise_cv_pct <= policy.max_aa_noise_cv_pct`.
  3. Measured speedup percentage satisfies:
     $$\text{speedup\_pct} > \max\big(\text{min\_speedup\_pct},\; \text{multiplier} \times \text{aa\_noise\_pct}\big)$$
  4. Separated `compile_time_sec` amortizes within the planned training run (`N_break_even < N_planned`).

---

## 3. Overall Validation Verdicts (`schemas/validation.schema.json`)

- **`accepted`**: G0–G5 all `pass`. Candidate is promoted and eligible for `evidence.status = "validated"`.
- **`provisional_candidate`**: G0–G3 `pass`, but G4 (or full end-to-end G5 verification) is `skipped` / `not_evaluated`. Recorded as `evidence.status = "provisional"`; cannot be cited as clinically/scientifically validated.
- **`rejected`**: Any of G0–G4 `fail`, or G5 `fail` (no statistically significant speedup above A/A noise floor or `invalid_thermal_drift`). Immediate fallback is triggered via `manage_run`.
