"""Safe AMP step supporting BF16 (SM >= 8.0) and FP16+GradScaler (SM 7.x)."""

from contextlib import nullcontext


def select_amp_dtype(major: int | None):
    import torch  # type: ignore

    if major is None:
        return None
    if major >= 8:
        return torch.bfloat16
    if major >= 7:
        return torch.float16
    return None


def train_amp_step(model, optimizer, x, y, loss_fn, max_grad_norm: float = 1.0) -> float:
    import torch  # type: ignore

    use_cuda = x.is_cuda
    major = torch.cuda.get_device_properties(x.device).major if use_cuda else None
    amp_dtype = select_amp_dtype(major) if use_cuda else None
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_cuda else None

    optimizer.zero_grad(set_to_none=True)
    ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if (use_cuda and amp_dtype is not None) else nullcontext()
    with ctx:
        pred = model(x)
        # Keep loss computation in FP32 for numerical stability.
        loss = loss_fn(pred.float(), y.float())

    if scaler is not None and use_scaler:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    return float(loss.detach())


if __name__ == "__main__":
    try:
        import torch  # type: ignore

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m = torch.nn.Linear(16, 4).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        val = train_amp_step(m, opt, torch.randn(8, 16, device=dev), torch.randn(8, 4, device=dev), torch.nn.MSELoss())
        print("AMP step loss:", round(val, 6))
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
