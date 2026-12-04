"""Protocol-preserving PyTorch training step avoiding per-step CPU-GPU syncs."""

from typing import Iterable


def build_adamw(params: Iterable, lr: float = 1e-3, use_cuda: bool = False):
    import torch  # type: ignore

    kwargs = {"lr": lr}
    if use_cuda and torch.cuda.is_available():
        kwargs["fused"] = True
    else:
        kwargs["foreach"] = True
    return torch.optim.AdamW(params, **kwargs)


def run_demo_steps(steps: int = 10, log_every: int = 5) -> list[float]:
    import torch  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.GELU(),
        torch.nn.Linear(128, 16),
    ).to(device)
    optimizer = build_adamw(model.parameters(), use_cuda=(device.type == "cuda"))
    loss_fn = torch.nn.MSELoss()

    running_loss = torch.zeros((), device=device)
    logged: list[float] = []

    for step in range(1, steps + 1):
        x = torch.randn(32, 64, device=device)
        y = torch.randn(32, 16, device=device)

        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

        # Accumulate detached scalar on-device; sync only at log_every.
        running_loss += loss.detach()
        if step % log_every == 0:
            logged.append((running_loss / log_every).item())
            running_loss.zero_()
    return logged


if __name__ == "__main__":
    try:
        import torch  # noqa: F401
        print("Logged losses:", run_demo_steps())
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
