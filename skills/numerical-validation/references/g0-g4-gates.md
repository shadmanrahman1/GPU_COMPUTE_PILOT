# G0-G4 Correctness Gate Specification

| Gate | Scope | Pass Criteria | On Failure |
| :--- | :--- | :--- | :--- |
| **G0** | Build / Import / Smoke | Clean compile & 1+ train/eval steps complete with expected shapes | Abort immediately; fix/revert |
| **G1** | Finite & Invariant Check | `torch.isfinite` true on all logits, losses, grads, and weights; 0 NaN/Inf | Immediate fallback (Rule 7) |
| **G2** | Single-Step Numerical Parity | Output & grad cosine sim >= 0.999 (FP32/compile) or >= 0.99 (AMP), relative L2 within tolerance | Isolate op to FP32 or revert |
| **G3** | Short-Horizon Convergence | N-step loss delta <= threshold vs baseline; no GradScaler collapse or grad explosion | Revert optimization |
| **G4** | End-to-End Task Parity | Validation metric within domain tolerance (e.g. <= 0.5% relative drop, stricter for clinical) | Reject candidate for production |
