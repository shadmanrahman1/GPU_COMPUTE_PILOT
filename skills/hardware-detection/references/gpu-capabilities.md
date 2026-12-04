# GPU Capability & Technique Eligibility Matrix

| Architecture | SM | FP16 Tensor Core | BF16 Tensor Core | TF32 | FP8 | FlashAttention / SDPA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Volta (V100) | 7.0 | Yes | No (emulated/slow) | No | No | Math / limited |
| Turing (T4, RTX 20xx) | 7.5 | Yes | No | No | No | Math / mem-eff |
| Ampere (A100, A10, RTX 30xx) | 8.0 / 8.6 | Yes | Yes | Yes | No | Yes (Flash/MemEff) |
| Ada Lovelace (L4, L40S, RTX 40xx) | 8.9 | Yes | Yes | Yes | Yes | Yes |
| Hopper (H100, H200) | 9.0 | Yes | Yes | Yes | Yes | Yes (FA2/FA3) |
| Blackwell (B100, B200, RTX 50xx) | 10.0 / 12.0 | Yes | Yes | Yes | Yes | Yes |

## Key Eligibility Rules

- **BF16**: Require SM >= 8.0 and CUDA >= 11.0. On SM 7.x (V100/T4), use FP16 + `GradScaler` or keep FP32.
- **TF32**: Require SM >= 8.0; accelerates FP32 matmuls/convs with 10-bit mantissa (check G2/G3 parity for sensitive tasks).
- **torch.compile (Inductor)**: Require PyTorch >= 2.0, working C++ compiler, and compatible Triton on Linux; verify SM >= 7.0 (best >= 8.0).
- **Multi-GPU (DDP/FSDP)**: Inspect interconnect (NVLink vs PCIe Gen3/4/5) before recommending gradient sharding over DDP.
