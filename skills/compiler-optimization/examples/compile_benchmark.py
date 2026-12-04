"""Safe torch.compile wrapper measuring compile warmup separately from steady-state."""

import time


def compile_if_supported(model, mode: str = "default"):
    import torch  # type: ignore

    if not hasattr(torch, "compile"):
        return model, False
    # Inductor on CPU or older setups may still work, but guard cleanly.
    try:
        compiled = torch.compile(model, mode=mode)
        return compiled, True
    except Exception:
        return model, False


def benchmark_compile_roi(steps_warmup: int = 3, steps_measure: int = 10) -> dict[str, float | bool]:
    import torch  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.nn.Sequential(
        torch.nn.Linear(64, 128),
        torch.nn.SiLU(),
        torch.nn.Linear(128, 64),
    ).to(device)
    x = torch.randn(16, 64, device=device)

    compiled, enabled = compile_if_supported(model, mode="default")

    t0 = time.perf_counter()
    for _ in range(steps_warmup):
        _ = compiled(x).sum()
    if device.type == "cuda":
        torch.cuda.synchronize()
    warmup_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(steps_measure):
        _ = compiled(x).sum()
    if device.type == "cuda":
        torch.cuda.synchronize()
    steady_ms = ((time.perf_counter() - t1) * 1000.0) / steps_measure

    return {
        "compiled": enabled,
        "warmup_and_compile_s": round(warmup_s, 4),
        "steady_step_ms": round(steady_ms, 4),
    }


if __name__ == "__main__":
    try:
        import torch  # noqa: F401
        print(benchmark_compile_roi())
    except ImportError:
        print("PyTorch not installed; module syntax verified.")
