---
name: medical-image-validation
description: Guard clinical and 3D volumetric medical imaging workloads (CT, MRI, pathology, segmentation/classification) against precision drift, voxel-spacing corruption, split leakage, and Dice/HD95/AUC regressions under G4 gates.
---

# Medical Image Validation

Clinical workloads carry strict safety tolerances: never accept speedups that degrade segmentation boundaries, calibration, or patient-level generalization.

## When to Load

- Optimizing 2D/3D medical imaging models (UNet/SegResNet/SwinUNETR, MONAI, nnU-Net, DICOM/NIfTI pipelines).
- Enabling AMP, `channels_last_3d`, sliding-window inference optimization, or CPU-to-GPU preprocessing offload.

## Concrete Checklist

1. **Patient-Level Split Integrity (Rule 3)**: Verify train/val/test splits remain strictly grouped by patient/study ID; never alter resampling spacing, HU windowing, or label mapping.
2. **FP32 Protection for Sensitive Ops**:
   - Keep HU/intensity z-score normalization, resampling coordinate grids, Dice/Tversky/Focal loss, and softmax probabilities in FP32.
   - Avoid FP16 for extreme class imbalance 3D segmentation unless Dice/CE loss runs inside `autocast(enabled=False)` with FP32 logits.
3. **3D Layout & Sliding-Window Parity**: If using `channels_last_3d` or overlapping patch inference (`sw_batch_size`, Gaussian blending), verify identical boundary outputs vs baseline.
4. **Enforce Clinical G4 Gates**: Check mean and per-class Dice, HD95 (surface distance), sensitivity/specificity, and calibration (ECE/Brier) on the held-out validation cohort.
5. **Small-Organ / Rare-Class Guard**: Inspect worst-case organ/lesion slice metrics, not just macro-average Dice.

## MCP Tool Mapping

- `inspect_project`: Audit MONAI/nnU-Net transforms, spacing, HU clipping, loss dtype, and patient split definitions.
- `validate_candidate`: Run G0-G4 gates with clinical G4 metric thresholds.
- `compare_and_report`: Record per-organ Dice/HD95/AUC deltas in the immutable receipt.

## Failure & Fallback Rules

- **Per-class Dice drops beyond clinical tolerance or HD95 degrades**: Trigger **Rule 7 Immediate Fallback**—force loss/normalization to FP32, disable TF32/BF16 on affected layers, or revert to baseline.
- **Resampling interpolation mismatch (`bilinear` vs `nearest` on masks)**: Halt immediately and restore exact interpolation mode.

## References & Examples

- `references/volumetric-3d-pitfalls.md`
- `references/clinical-metric-gates.md`
- `examples/dice_parity_check.py`
