"""Benchmark runner with warmup exclusion, A/A noise control, interleaved A/B, and thermal drift detection."""

from __future__ import annotations

import re
import shutil
import subprocess
import time
import uuid
from typing import Any, Callable

import numpy as np
import torch

from computepilot_worker.harness import WorkloadHarness, load_harness
from computepilot_worker.profiler import profile_workload
from computepilot_worker.torch_adapter import configure_adapter, parse_technique_spec


def empty_gpu_telemetry() -> dict[str, float | None]:
    """Return null-initialized gpu_telemetry dict matching benchmark.schema.json."""
    return {
        "utilization_pct": None,
        "temperature_c": None,
        "power_w": None,
        "clock_sm_mhz_start": None,
        "clock_sm_mhz_end": None,
    }


def sample_gpu_telemetry(device: torch.device | str) -> dict[str, float | None]:
    """Sample real GPU telemetry via nvidia-smi if CUDA is active; otherwise return all None."""
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return empty_gpu_telemetry()
    smi = shutil.which("nvidia-smi")
    if not smi:
        return empty_gpu_telemetry()

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    try:
        proc = subprocess.run(
            [
                smi,
                f"--id={idx}",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return empty_gpu_telemetry()
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 4:
            return empty_gpu_telemetry()

        def _f(val: str) -> float | None:
            try:
                v = float(val)
                return v if np.isfinite(v) else None
            except ValueError:
                return None

        sm_clock = _f(parts[3])
        return {
            "utilization_pct": _f(parts[0]),
            "temperature_c": _f(parts[1]),
            "power_w": _f(parts[2]),
            "clock_sm_mhz_start": sm_clock,
            "clock_sm_mhz_end": sm_clock,
        }
    except Exception:
        return empty_gpu_telemetry()


def detect_thermal_drift(
    gpu_telemetry: dict[str, float | None],
    max_sm_clock_drop_pct: float = 10.0,
    max_temperature_c: float = 85.0,
) -> tuple[bool, str | None]:
    """Detect excessive GPU SM clock drop or thermal throttling from telemetry."""
    start_clk = gpu_telemetry.get("clock_sm_mhz_start")
    end_clk = gpu_telemetry.get("clock_sm_mhz_end")
    temp_c = gpu_telemetry.get("temperature_c")

    if start_clk is not None and end_clk is not None and start_clk > 0:
        drop_pct = ((start_clk - end_clk) / start_clk) * 100.0
        if drop_pct > max_sm_clock_drop_pct:
            return (
                True,
                f"SM clock dropped by {drop_pct:.2f}% (limit {max_sm_clock_drop_pct:.2f}%): "
                f"{start_clk} MHz -> {end_clk} MHz",
            )

    if temp_c is not None and temp_c > max_temperature_c:
        return (
            True,
            f"GPU temperature {temp_c:.1f}C exceeded limit {max_temperature_c:.1f}C",
        )

    return False, None


def _sync_if_cuda(dev: torch.device) -> None:
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _slug_technique(technique: str | list[str] | dict[str, Any]) -> str:
    canonical, _, _ = parse_technique_spec(technique)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", canonical).strip("_")
    return slug[:32] or "tech"


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError(f"Benchmark exceeded max_duration_sec budget ({stage}).")


def run_benchmark(
    workload: WorkloadHarness | str,
    technique: str | list[str] | dict[str, Any] = "baseline",
    *,
    plan_id: str = "plan-local",
    run_id: str | None = None,
    role: str = "baseline",
    device: str = "auto",
    batch_size: int | None = None,
    warmup_steps: int = 2,
    steps: int = 8,
    seed: int = 42,
    include_profiler: bool = False,
    aa_noise_cv_pct: float | None = None,
    max_sm_clock_drop_pct: float = 10.0,
    max_temperature_c: float = 85.0,
    telemetry_sampler: Callable[[torch.device | str], dict[str, float | None]] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run a single deterministic benchmark pass and emit metrics matching benchmark.schema.json."""
    _check_deadline(deadline, "before loading workload")
    harness = load_harness(workload) if isinstance(workload, str) else workload
    eff_device = (
        "cuda"
        if (device == "auto" and torch.cuda.is_available())
        else ("cpu" if device == "auto" else device)
    )
    dev = torch.device(eff_device)
    eff_bs = int(batch_size or harness.default_batch_size)
    eff_run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
    sampler = telemetry_sampler or sample_gpu_telemetry

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    tel_start = sampler(dev)
    step_latencies_ms: list[float] = []
    status = "completed"
    t_wall_start = time.perf_counter()

    adapter_ctx = None
    canonical_tech, _, _ = parse_technique_spec(technique)
    recorded_technique = canonical_tech
    compile_time_sec = 0.0

    try:
        harness.seed_everything(seed)
        model = harness.build_model(dev)
        model, adapter_ctx = configure_adapter(model, technique, dev)
        recorded_technique = adapter_ctx.applied_technique
        optimizer = harness.build_optimizer(model, technique_cfg={"technique": adapter_ctx.technique})
        batch = harness.get_fixed_batch(eff_bs, seed=seed, device=dev)

        # Warmup steps excluded from steady-state timing
        for _ in range(max(0, warmup_steps)):
            _check_deadline(deadline, "during warmup")
            adapter_ctx.run_step(lambda: harness.train_step(model, optimizer, batch, adapter_ctx))
            _sync_if_cuda(dev)

        # Steady-state measured steps
        for _ in range(max(1, steps)):
            _check_deadline(deadline, "during measured steps")
            _sync_if_cuda(dev)
            t0 = time.perf_counter()
            adapter_ctx.run_step(lambda: harness.train_step(model, optimizer, batch, adapter_ctx))
            _sync_if_cuda(dev)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_latencies_ms.append(dt_ms)
        compile_time_sec = float(adapter_ctx.compile_time_sec)
    except TimeoutError:
        raise
    except Exception:
        status = "failed"
    finally:
        if adapter_ctx is not None:
            compile_time_sec = float(adapter_ctx.compile_time_sec)
            adapter_ctx.restore()

    wall_clock_sec = time.perf_counter() - t_wall_start
    tel_end = sampler(dev)

    merged_tel: dict[str, float | None] = {
        "utilization_pct": tel_end.get("utilization_pct") or tel_start.get("utilization_pct"),
        "temperature_c": tel_end.get("temperature_c") if tel_end.get("temperature_c") is not None else tel_start.get("temperature_c"),
        "power_w": tel_end.get("power_w") if tel_end.get("power_w") is not None else tel_start.get("power_w"),
        "clock_sm_mhz_start": tel_start.get("clock_sm_mhz_start"),
        "clock_sm_mhz_end": tel_end.get("clock_sm_mhz_end"),
    }

    if status == "completed":
        drifted, _reason = detect_thermal_drift(
            merged_tel,
            max_sm_clock_drop_pct=max_sm_clock_drop_pct,
            max_temperature_c=max_temperature_c,
        )
        if drifted:
            status = "invalid_thermal_drift"

    if step_latencies_ms:
        arr = np.asarray(step_latencies_ms, dtype=np.float64)
        median_ms = float(np.median(arr))
        p95_ms = float(np.percentile(arr, 95))
        total_measured_sec = float(np.sum(arr) / 1000.0)
        samples_per_sec = (
            float((eff_bs * len(step_latencies_ms)) / total_measured_sec)
            if total_measured_sec > 0
            else 0.0
        )
    else:
        median_ms = 0.0
        p95_ms = 0.0
        samples_per_sec = 0.0

    if dev.type == "cuda" and torch.cuda.is_available():
        peak_alloc_mb: float | None = round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 4)
        peak_res_mb: float | None = round(torch.cuda.max_memory_reserved(dev) / (1024.0 * 1024.0), 4)
    else:
        peak_alloc_mb = None
        peak_res_mb = None

    profiler_summary: dict[str, Any] | None = None
    if include_profiler and status == "completed":
        profiler_summary = profile_workload(
            harness,
            technique=technique,
            device=str(dev),
            batch_size=eff_bs,
            warmup_steps=1,
            profile_steps=min(3, max(1, steps)),
            seed=seed,
            deadline=deadline,
        )

    return {
        "run_id": eff_run_id,
        "plan_id": plan_id,
        "role": role,
        "technique": recorded_technique,
        "status": status,
        "step_latency_median_ms": round(median_ms, 6),
        "step_latency_p95_ms": round(p95_ms, 6),
        "samples_per_sec": round(samples_per_sec, 4),
        "wall_clock_sec": round(wall_clock_sec, 6),
        "compile_time_sec": round(compile_time_sec, 6),
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_res_mb,
        "aa_noise_cv_pct": aa_noise_cv_pct,
        "gpu_telemetry": merged_tel,
        "profiler_summary": profiler_summary,
    }


def run_aa_noise_control(
    workload: WorkloadHarness | str,
    technique: str | list[str] | dict[str, Any] = "baseline",
    *,
    plan_id: str = "plan-local",
    repeats: int = 2,
    device: str = "auto",
    batch_size: int | None = None,
    warmup_steps: int = 2,
    steps: int = 8,
    seed: int = 42,
    telemetry_sampler: Callable[[torch.device | str], dict[str, float | None]] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run >=2 identical baseline passes to quantify measurement noise floor (aa_noise_cv_pct)."""
    _check_deadline(deadline, "before A/A noise control")
    eff_repeats = max(2, int(repeats))
    runs: list[dict[str, Any]] = []

    for idx in range(eff_repeats):
        _check_deadline(deadline, f"before A/A repeat {idx}")
        role = "baseline" if idx == 0 else "aa_noise"
        r = run_benchmark(
            workload,
            technique=technique,
            plan_id=plan_id,
            run_id=f"{plan_id}-aa-{idx}-{uuid.uuid4().hex[:8]}",
            role=role,
            device=device,
            batch_size=batch_size,
            warmup_steps=warmup_steps,
            steps=steps,
            seed=seed,
            telemetry_sampler=telemetry_sampler,
            deadline=deadline,
        )
        runs.append(r)

    valid_runs = [r for r in runs if r["status"] == "completed"]
    if len(valid_runs) < 2:
        raise RuntimeError(
            f"A/A noise control rejected: only {len(valid_runs)}/{eff_repeats} runs completed without failure or thermal drift."
        )

    medians = [float(r["step_latency_median_ms"]) for r in valid_runs]
    arr = np.asarray(medians, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    cv_pct = round((std_ms / mean_ms) * 100.0, 4) if mean_ms > 0 else 0.0
    rel_drift_pct = (
        round((abs(medians[1] - medians[0]) / medians[0]) * 100.0, 4)
        if medians[0] > 0
        else 0.0
    )

    for r in valid_runs:
        r["aa_noise_cv_pct"] = cv_pct

    return {
        "plan_id": plan_id,
        "repeats": eff_repeats,
        "aa_noise_cv_pct": cv_pct,
        "relative_drift_pct": rel_drift_pct,
        "median_latencies_ms": medians,
        "runs": runs,
    }


def run_interleaved_ab(
    workload: WorkloadHarness | str,
    baseline_technique: str | list[str] | dict[str, Any] = "baseline",
    candidate_technique: str | list[str] | dict[str, Any] = "channels_last",
    *,
    plan_id: str = "plan-local",
    rounds: int = 2,
    device: str = "auto",
    batch_size: int | None = None,
    warmup_steps: int = 2,
    steps: int = 8,
    seed: int = 42,
    telemetry_sampler: Callable[[torch.device | str], dict[str, float | None]] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Execute interleaved A -> B -> A -> B benchmark rounds to mitigate temporal drift."""
    _check_deadline(deadline, "before interleaved A/B")
    harness = load_harness(workload) if isinstance(workload, str) else workload
    eff_rounds = max(1, int(rounds))
    cand_slug = _slug_technique(candidate_technique)
    schedule: list[tuple[str, str | list[str] | dict[str, Any]]] = []
    baseline_runs: list[dict[str, Any]] = []
    candidate_runs: list[dict[str, Any]] = []
    ordered_runs: list[dict[str, Any]] = []

    for r_idx in range(eff_rounds):
        _check_deadline(deadline, f"before round {r_idx} baseline")
        b_run = run_benchmark(
            harness,
            technique=baseline_technique,
            plan_id=plan_id,
            run_id=f"{plan_id}-{cand_slug}-A-{r_idx}-{uuid.uuid4().hex[:8]}",
            role="baseline" if r_idx == 0 else "aa_noise",
            device=device,
            batch_size=batch_size,
            warmup_steps=warmup_steps,
            steps=steps,
            seed=seed,
            telemetry_sampler=telemetry_sampler,
            deadline=deadline,
        )
        baseline_runs.append(b_run)
        ordered_runs.append(b_run)
        schedule.append(("A", baseline_technique))

        _check_deadline(deadline, f"before round {r_idx} candidate")
        c_run = run_benchmark(
            harness,
            technique=candidate_technique,
            plan_id=plan_id,
            run_id=f"{plan_id}-{cand_slug}-B-{r_idx}-{uuid.uuid4().hex[:8]}",
            role="candidate",
            device=device,
            batch_size=batch_size,
            warmup_steps=warmup_steps,
            steps=steps,
            seed=seed,
            telemetry_sampler=telemetry_sampler,
            deadline=deadline,
        )
        candidate_runs.append(c_run)
        ordered_runs.append(c_run)
        schedule.append(("B", candidate_technique))

    valid_b = [r for r in baseline_runs if r["status"] == "completed"]
    valid_c = [r for r in candidate_runs if r["status"] == "completed"]
    excluded_run_ids = [r["run_id"] for r in ordered_runs if r["status"] != "completed"]

    if valid_b and valid_c:
        a_meds = np.asarray([r["step_latency_median_ms"] for r in valid_b], dtype=np.float64)
        b_meds = np.asarray([r["step_latency_median_ms"] for r in valid_c], dtype=np.float64)
        a_mean = float(np.mean(a_meds))
        b_mean = float(np.mean(b_meds))
        aa_cv_pct = (
            round((float(np.std(a_meds, ddof=1)) / a_mean) * 100.0, 4)
            if len(a_meds) > 1 and a_mean > 0
            else None
        )
        for r in ordered_runs:
            if r["status"] == "completed":
                r["aa_noise_cv_pct"] = aa_cv_pct
        speedup = round(a_mean / b_mean, 4) if (a_mean > 0 and b_mean > 0) else None
    else:
        a_mean = 0.0
        b_mean = 0.0
        aa_cv_pct = None
        speedup = None

    return {
        "plan_id": plan_id,
        "interleaved": True,
        "rounds": eff_rounds,
        "sequence": ["A" if label == "A" else "B" for label, _ in schedule],
        "baseline_median_ms": round(a_mean, 6),
        "candidate_median_ms": round(b_mean, 6),
        "aa_noise_cv_pct": aa_cv_pct,
        "measured_speedup": speedup,
        "excluded_run_ids": excluded_run_ids,
        "baseline_runs": baseline_runs,
        "candidate_runs": candidate_runs,
        "runs": ordered_runs,
    }
