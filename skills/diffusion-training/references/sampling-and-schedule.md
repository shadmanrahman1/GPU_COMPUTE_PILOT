# Preserving Diffusion Protocol Invariants

Never silently change any of the following during performance tuning:
1. **Noise Schedule & Prediction Target**: `epsilon`, `v_prediction`, or flow-matching velocity targets must remain identical.
2. **Timestep Sampling Distribution**: Uniform, logit-normal, or importance-sampled timestep distributions directly shape convergence.
3. **Loss Weighting**: Min-SNR gamma weighting or EDM weighting must stay in FP32 and use identical coefficients.
4. **Latent Scaling**: Keep exact `scaling_factor` / `shift_factor` when encoding/caching latents; if `DiagonalGaussianDistribution.sample()` is used during online training, pre-caching `mean` alone changes data variance!
