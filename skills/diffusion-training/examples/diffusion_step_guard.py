"""Protocol-preserving diffusion training utilities: FP32 schedule math and batched EMA."""


def update_ema_foreach(ema_params: list, model_params: list, decay: float) -> None:
    import torch  # type: ignore

    with torch.no_grad():
        # Identical math to: ema = decay * ema + (1 - decay) * param
        if hasattr(torch, "_foreach_lerp_") and ema_params:
            torch._foreach_lerp_(ema_params, model_params, 1.0 - decay)
        else:
            for e, p in zip(ema_params, model_params):
                e.lerp_(p.detach(), 1.0 - decay)


def fp32_noise_blend(latents, noise, alpha_cumprod_t):
    """Compute noisy latents in FP32 to avoid low-precision schedule drift."""
    import torch  # type: ignore

    lat_f = latents.float()
    noise_f = noise.float()
    a = alpha_cumprod_t.float()
    return torch.sqrt(a) * lat_f + torch.sqrt(1.0 - a) * noise_f


if __name__ == "__main__":
    try:
        import torch  # type: ignore

        ema = [torch.zeros(8, 8)]
        cur = [torch.ones(8, 8)]
        update_ema_foreach(ema, cur, decay=0.99)
        noisy = fp32_noise_blend(torch.ones(2, 4), torch.zeros(2, 4), torch.tensor([[0.64], [0.36]]))
        print("EMA sample:", round(float(ema[0][0, 0]), 4), "Noisy norm:", round(float(noisy.norm()), 4))
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
