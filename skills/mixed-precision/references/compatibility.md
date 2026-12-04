# Mixed Precision Compatibility & Selection Guide

| Criterion | FP32 | TF32 | BF16 | FP16 + GradScaler |
| :--- | :--- | :--- | :--- | :--- |
| Min SM | Any | 8.0 | 8.0 | 7.0 (Tensor Core) |
| Dynamic Range | Full | Full | Full (FP32 exponent) | Narrow (needs GradScaler) |
| Mantissa Precision | 23 bits | 10 bits | 7 bits | 10 bits |
| Memory Savings (activations) | 1x | 1x | ~0.5x | ~0.5x |
| Clinical / High-DR Loss Risk | Lowest | Low | Low-Medium | Medium-High |

## Selection Decision Order

1. SM >= 8.0 and standard DL workload -> **BF16 autocast** (FP32 master weights).
2. SM 7.0/7.5 -> **FP16 autocast + GradScaler**.
3. Need FP32 dynamic range & 10-bit mantissa without changing dtypes -> **TF32** (`torch.set_float32_matmul_precision("high")`), verify G2/G3.
4. Any G1-G4 failure -> Force failing sub-module to FP32 (`autocast(enabled=False)`), or revert to FP32 baseline.
