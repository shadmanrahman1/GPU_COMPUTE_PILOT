# A/A Noise Floor & Statistical Protocol

## Why A/A Testing Is Mandatory

Cloud GPUs, shared CPU hosts, and thermal boost clocks commonly create 2-6% run-to-run drift with zero code changes. Without an A/A check, normal noise is mistaken for optimization gain.

## Minimum Protocol

1. **Warmup**: >= 5 steady steps (or compile stabilization + 5 steady steps).
2. **Measured Sample Size**: >= 20 steps per trial (more if step time < 10 ms to avoid timer jitter).
3. **Summary Metrics**:
   - Report **median** and **IQR** (or p50/p95) rather than mean alone (mean is skewed by GC/OS spikes).
   - `aa_noise_pct = abs(med_A2 - med_A1) / med_A1 * 100`
   - **Minimum Detectable Effect (MDE)**: `max(2.0%, 2.0 * aa_noise_pct)`.
4. **Verdict Threshold**: Claim speedup only if `speedup_pct > MDE` AND all G0-G4 gates pass.
