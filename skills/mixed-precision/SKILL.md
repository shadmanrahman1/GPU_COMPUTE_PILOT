---
name: mixed-precision
description: Configure hardware-appropriate AMP (BF16, FP16+GradScaler, TF32, FP8) safely while preserving loss scaling, FP32 sensitive ops, and G0-G4 numerical parity.
---

# Mixed Precision

Match precision format to hardware Tensor Cores and numerical dynamic range requirements.

## When to Load

- Model runs in pure FP32 on Tensor Core hardware (SM >= 7.0).
- Training uses FP16 without `GradScaler`, hits NaN/Inf underflows, or uses BF16 on unsupported pre-Ampere GPUs.

## Concrete Checklist

1. **Check Hardware Support** (`hardware-detection`):
   - SM >= 8.0: Prefer `torch.bfloat16` autocast (no `GradScaler` needed).
   - SM 7.0 / 7.5: Use `torch.float16` autocast with `torch.amp.GradScaler("cuda")`.
   - SM >= 8.9: Evaluate FP8 only after BF16 baseline and strict G2-G4 checks.
2. **Use `torch.amp.autocast("cuda", dtype=...)`**: Keep master weights and optimizer states in FP32 unless explicitly auditing memory-only regimes.
3. **GradScaler Hygiene (FP16 only)**:
   - Call `scaler.scale(loss).backward()`.
   - If clipping gradients, call `scaler.unscale_(optimizer)` BEFORE `clip_grad_norm_`.
   - Call `scaler.step(optimizer)` and `scaler.update()`.
4. **Keep Sensitive Reductions in FP32**: Softmax, LayerNorm/RMSNorm, log-sum-exp, Dice/cross-entropy losses, and medical intensity normalizations.
5. **Validate**: Run `numerical-validation` G1-G3 (and `medical-image-validation` G4 if clinical) immediately after enabling AMP.

## MCP Tool Mapping

- `detect_environment`: Verify SM >= 8.0 for BF16/TF32 or SM >= 8.9 for FP8.
- `recommend_optimizations`: Select FP16 vs BF16 strategy.
- `validate_candidate`: Verify zero NaN/Inf (G1), tensor parity (G2), and loss trajectory (G3).

## Failure & Fallback Rules

- **BF16 requested on SM < 8.0**: Reject BF16; fall back to FP16 + `GradScaler` (or FP32 if G2/G3 fails).
- **Repeated FP16 `GradScaler` underflow/overflow or scale collapse**: Exclude unstable custom loss/norm via `autocast(enabled=False)` with `.float()` inputs, or fall back to BF16/FP32.

## References & Examples

- `references/fp16.md`
- `references/bf16.md`
- `references/compatibility.md`
- `examples/amp_autocast_step.py`
