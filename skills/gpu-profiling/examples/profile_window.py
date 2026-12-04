"""Synchronized step timer and bounded torch.profiler window helper."""

from contextlib import nullcontext
import time


def measure_steps_ms(step_fn, warmup: int = 3, active: int = 5) -> list[float]:
    try:
        import torch  # type: ignore
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False

    for _ in range(warmup):
        step_fn()

    if has_cuda:
        import torch  # type: ignore
        torch.cuda.synchronize()

    durations_ms: list[float] = []
    for _ in range(active):
        t0 = time.perf_counter()
        step_fn()
        if has_cuda:
            import torch  # type: ignore
            torch.cuda.synchronize()
        durations_ms.append((time.perf_counter() - t0) * 1000.0)
    return durations_ms


def run_bounded_profile(step_fn, total_steps: int = 7) -> str:
    try:
        import torch  # type: ignore
        from torch.profiler import ProfilerActivity, profile, schedule  # type: ignore
    except ImportError:
        return "PyTorch profiler unavailable."

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    sched = schedule(wait=2, warmup=2, active=3, repeat=1)
    ctx = profile(activities=activities, schedule=sched) if total_steps >= 7 else nullcontext()
    with ctx as prof:
        for _ in range(total_steps):
            step_fn()
            if prof is not None:
                prof.step()
    if prof is None:
        return "Skipped profiler (total_steps < 7)."
    return prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=8)


if __name__ == "__main__":
    counter = 0

    def dummy_step() -> None:
        global counter
        counter += sum(range(1000))

    print("Step times (ms):", [round(x, 4) for x in measure_steps_ms(dummy_step)])
    print(run_bounded_profile(dummy_step))
