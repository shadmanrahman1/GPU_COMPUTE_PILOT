# Reference Tolerances by Precision & Compiler Regime

| Candidate Regime vs FP32 Baseline | Output Rel-L2 Max | Loss Abs/Rel Delta (1-step) | Min Cosine Similarity |
| :--- | :--- | :--- | :--- |
| Eager refactor / DataLoader / Fused AdamW | <= 1e-5 | <= 1e-5 | >= 0.99999 |
| `torch.compile` (FP32) | <= 1e-4 | <= 1e-4 | >= 0.9999 |
| TF32 (SM >= 8.0) | <= 5e-3 | <= 5e-3 | >= 0.999 |
| FP16 AMP | <= 1e-2 | <= 1e-2 | >= 0.995 |
| BF16 AMP | <= 2e-2 | <= 2e-2 | >= 0.99 |

Note: Tight tolerances apply to deterministic single-step comparisons on identical input batches; stochastic layers (Dropout) require identical RNG state or `model.eval()` for G2.
