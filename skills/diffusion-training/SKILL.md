---
name: diffusion-training
description: Optimize diffusion and flow-matching training (UNet, DiT, VAE, text encoders) via SDPA/FlashAttention, latent caching, channels-last, frozen encoder hygiene, and EMA efficiency while preserving noise schedules and loss weighting.
---

# Diffusion Training Optimization

Accelerate iterative denoising models without altering noise schedules, timestep sampling, SNR weighting, or EMA mathematics.

## When to Load

- Training or fine-tuning UNet, DiT, ControlNet, LoRA, or latent diffusion / flow-matching models.
- Attention layers, frozen VAE/CLIP encoders, or EMA updates dominate step time or VRAM.

## Concrete Checklist

1. **Protect Scientific Protocol (Rule 3)**: Lock noise schedule (`beta_schedule`, prediction type `epsilon`/`v_prediction`/`flow`), timestep sampling distribution, SNR loss weighting, and EMA decay formula.
2. **Frozen Encoders (`VAE` / Text Encoders)**:
   - Verify `.eval()`, `requires_grad_(False)`, and `with torch.no_grad():` (or `torch.inference_mode():`).
   - If augmentations are deterministic/absent, pre-cache VAE latents and text embeddings cleanly—preserving exact scaling factor (`vae.config.scaling_factor`) and stochastic latent sampling (`sample()` vs `mode()`) semantics.
3. **Attention Acceleration**: Route attention through `F.scaled_dot_product_attention` (SDPA) so FlashAttention/MemEff kernels activate automatically on supported shapes/dtypes (BF16/FP16).
4. **Layout & Precision**:
   - Evaluate `channels_last` for 2D UNet convolutions + VAE.
   - Keep noise scheduling, timestep embeddings, loss weighting, and EMA shadow weights in FP32 (`mixed-precision`).
5. **EMA Update Overhead**: Use `foreach` / multi-tensor `lerp_` or update EMA every `k` steps only if approved (note: changing EMA cadence alters protocol; prefer optimizing the tensor copy via `torch._foreach_lerp_` to keep exact per-step math).

## MCP Tool Mapping

- `inspect_project`: Detect UNet/DiT attention implementation, frozen VAE/text encoder placement, and EMA loop.
- `recommend_optimizations`: Prioritize SDPA, `no_grad` frozen encoders, `channels_last`, and BF16/FP16.
- `validate_candidate`: Verify G1-G3 loss/grad parity and G4 sample/reconstruction quality parity.

## Failure & Fallback Rules

- **SDPA kernel ineligible (odd head dim, custom attention mask dtype)**: Verify mask shape/dtype (`bool` or matching AMP dtype) or fall back to math SDPA.
- **Latent caching breaks random crop/color jitter augmentations**: Disable latent caching whenever spatial/photometric augmentations run per epoch (Rule 3).
- **FP16 NaN in cross-attention or SNR loss**: Switch to BF16 (if SM >= 8.0) or keep attention softmax & loss weighting in FP32.

## References & Examples

- `references/unet-dit-kernels.md`
- `references/sampling-and-schedule.md`
- `examples/diffusion_step_guard.py`
