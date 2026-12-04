# Clinical G4 Gate Thresholds (Guidance)

| Metric | Typical Parity Guardrail vs Baseline | Failure Action |
| :--- | :--- | :--- |
| Mean Dice (3D segmentation) | Delta >= -0.002 (-0.2% absolute) | Fallback (Rule 7) |
| Per-class / Small-lesion Dice | Delta >= -0.005 (-0.5% absolute) | Isolate FP32 or fallback |
| HD95 (95th percentile Hausdorff, mm) | No statistically significant regression | Fallback (Rule 7) |
| Patient-level AUROC / Sensitivity | Delta >= -0.002 | Fallback (Rule 7) |
| Calibration (ECE) | No degradation beyond baseline noise | Keep logits/temperature scaling FP32 |

Note: Always verify zero `NaN` slices and identical patient count in validation outputs.
