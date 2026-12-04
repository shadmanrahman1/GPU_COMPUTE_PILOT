"""PyTorch CPU/CUDA profiler summary extractor for bottleneck identification."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.profiler import ProfilerActivity, profile

from computepilot_worker.harness import WorkloadHarness, load_harness
from computepilot_worker.torch_adapter import configure_adapter

_COMPUTE_PREFIXES = (
    "aten::conv",
    "aten::cudnn_convolution",
    "aten::mkldnn_convolution",
    "aten::convolution",
    "aten::mm",
    "aten::bmm",
    "aten::addmm",
    "aten::matmul",
    "aten::linear",
    "aten::scaled_dot_product_attention",
    "aten::_convolution",
    "aten::batch_norm",
    "aten::group_norm",
    "aten::layer_norm",
    "aten::silu",
    "aten::relu",
    "aten::gelu",
)

_SYNC_KEYWORDS = ("synchronize", "stream_synchronize", "device_synchronize", "wait_event")
_MEM_COPY_KEYWORDS = ("aten::copy_", "aten::to", "aten::_to_copy", "cudaMemcpy")
_ALLOC_KEYWORDS = ("aten::empty", "aten::zeros", "aten::ones", "aten::full")


def _classify_op(name: str) -> str:
    lower = name.lower()
    if any(k.lower() in lower for k in _SYNC_KEYWORDS):
        return "sync"
    if any(k.lower() in lower for k in _MEM_COPY_KEYWORDS):
        return "copy_transfer"
    if any(k.lower() in lower for k in _ALLOC_KEYWORDS):
        return "allocation"
    if any(lower.startswith(p) for p in _COMPUTE_PREFIXES):
        return "compute"
    return "overhead"


def summarize_profiler_events(
    events: Any,
    device: str,
    steps_profiled: int,
    top_k: int = 12,
) -> dict[str, Any]:
    """Convert torch.profiler key_averages() into a structured profiler_summary dict."""
    rows: list[dict[str, Any]] = []
    total_self_cpu_us = 0.0
    total_self_cuda_us = 0.0
    compute_us = 0.0
    overhead_us = 0.0
    sync_us = 0.0
    copy_us = 0.0
    alloc_us = 0.0

    for ev in events:
        name = str(getattr(ev, "key", getattr(ev, "name", "unknown")))
        count = int(getattr(ev, "count", 0))
        self_cpu_us = float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)
        cpu_us = float(getattr(ev, "cpu_time_total", self_cpu_us) or 0.0)
        self_cuda_us = float(
            getattr(ev, "self_device_time_total", getattr(ev, "self_cuda_time_total", 0.0)) or 0.0
        )
        cuda_us = float(
            getattr(ev, "device_time_total", getattr(ev, "cuda_time_total", self_cuda_us)) or 0.0
        )

        total_self_cpu_us += self_cpu_us
        total_self_cuda_us += self_cuda_us

        primary_us = self_cuda_us if ("cuda" in device and total_self_cuda_us > 0) else self_cpu_us
        category = _classify_op(name)
        if category == "compute":
            compute_us += self_cpu_us
        else:
            overhead_us += self_cpu_us
        if category == "sync":
            sync_us += self_cpu_us
        elif category == "copy_transfer":
            copy_us += self_cpu_us
        elif category == "allocation":
            alloc_us += self_cpu_us

        rows.append(
            {
                "name": name,
                "category": category,
                "count": count,
                "self_cpu_time_ms": round(self_cpu_us / 1000.0, 4),
                "cpu_time_ms": round(cpu_us / 1000.0, 4),
                "self_cuda_time_ms": round(self_cuda_us / 1000.0, 4),
                "cuda_time_ms": round(cuda_us / 1000.0, 4),
                "_sort_us": max(self_cuda_us, self_cpu_us),
                "_primary_us": primary_us,
            }
        )

    denom_us = total_self_cpu_us if total_self_cpu_us > 0 else 1.0
    rows.sort(key=lambda r: r["_sort_us"], reverse=True)
    top_operators: list[dict[str, Any]] = []
    for r in rows[:top_k]:
        top_operators.append(
            {
                "name": r["name"],
                "category": r["category"],
                "count": r["count"],
                "self_cpu_time_ms": r["self_cpu_time_ms"],
                "cpu_time_ms": r["cpu_time_ms"],
                "self_cuda_time_ms": r["self_cuda_time_ms"],
                "cuda_time_ms": r["cuda_time_ms"],
                "pct_total": round((r["self_cpu_time_ms"] * 1000.0 / denom_us) * 100.0, 2),
            }
        )

    compute_pct = round((compute_us / denom_us) * 100.0, 2)
    overhead_pct = round((overhead_us / denom_us) * 100.0, 2)

    bottlenecks: list[dict[str, Any]] = []
    if sync_us > 0.02 * denom_us:
        bottlenecks.append(
            {
                "category": "synchronization",
                "signal": "explicit_or_implicit_sync",
                "time_ms": round(sync_us / 1000.0, 4),
                "pct_total": round((sync_us / denom_us) * 100.0, 2),
                "recommendation": "Avoid per-step .item() or blocking host-device syncs inside the training loop.",
            }
        )
    if copy_us > 0.08 * denom_us:
        bottlenecks.append(
            {
                "category": "memory_transfer",
                "signal": "aten::copy_or_to",
                "time_ms": round(copy_us / 1000.0, 4),
                "pct_total": round((copy_us / denom_us) * 100.0, 2),
                "recommendation": "Use pinned memory, non_blocking transfers, or channels_last layout consistency.",
            }
        )
    if alloc_us > 0.08 * denom_us:
        bottlenecks.append(
            {
                "category": "allocation",
                "signal": "frequent_tensor_allocations",
                "time_ms": round(alloc_us / 1000.0, 4),
                "pct_total": round((alloc_us / denom_us) * 100.0, 2),
                "recommendation": "Reduce temporary allocations or enable torch_compile / fused operations.",
            }
        )
    if overhead_pct > 45.0:
        bottlenecks.append(
            {
                "category": "framework_overhead",
                "signal": "high_non_compute_ratio",
                "time_ms": round(overhead_us / 1000.0, 4),
                "pct_total": overhead_pct,
                "recommendation": "Consider torch_compile, fused_adamw, or larger batch size to amortize Python/dispatch overhead.",
            }
        )

    return {
        "device": device,
        "steps_profiled": steps_profiled,
        "top_operators": top_operators,
        "compute_vs_overhead": {
            "total_cpu_time_ms": round(total_self_cpu_us / 1000.0, 4),
            "compute_time_ms": round(compute_us / 1000.0, 4),
            "overhead_time_ms": round(overhead_us / 1000.0, 4),
            "compute_pct": compute_pct,
            "overhead_pct": overhead_pct,
            "total_cuda_time_ms": round(total_self_cuda_us / 1000.0, 4),
        },
        "detected_bottlenecks": bottlenecks,
    }


def profile_workload(
    workload: WorkloadHarness | str,
    technique: str | list[str] | dict[str, Any] = "baseline",
    device: str = "auto",
    batch_size: int | None = None,
    warmup_steps: int = 1,
    profile_steps: int = 3,
    seed: int = 42,
    top_k: int = 12,
    *,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Profile a WorkloadHarness for `profile_steps` and return a structured profiler_summary."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Profile execution exceeded max_duration_sec budget before loading workload.")

    harness = load_harness(workload) if isinstance(workload, str) else workload
    eff_device = "cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device)
    dev = torch.device(eff_device)
    eff_bs = int(batch_size or harness.default_batch_size)

    adapter_ctx = None
    try:
        harness.seed_everything(seed)
        model = harness.build_model(dev)
        model, adapter_ctx = configure_adapter(model, technique, dev)
        optimizer = harness.build_optimizer(model, technique_cfg={"technique": adapter_ctx.technique})
        batch = harness.get_fixed_batch(eff_bs, seed=seed, device=dev)

        for _ in range(max(0, warmup_steps)):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Profile execution exceeded max_duration_sec budget during warmup.")
            adapter_ctx.run_step(lambda: harness.train_step(model, optimizer, batch, adapter_ctx))
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

        activities = [ProfilerActivity.CPU]
        if dev.type == "cuda" and torch.cuda.is_available():
            activities.append(ProfilerActivity.CUDA)

        with profile(activities=activities, record_shapes=False, profile_memory=False) as prof:
            for _ in range(max(1, profile_steps)):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Profile execution exceeded max_duration_sec budget during profiling.")
                adapter_ctx.run_step(lambda: harness.train_step(model, optimizer, batch, adapter_ctx))
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)

        sort_by = "self_cuda_time_total" if (dev.type == "cuda" and torch.cuda.is_available()) else "self_cpu_time_total"
        events = prof.key_averages()
        summary = summarize_profiler_events(
            events=events,
            device=str(dev),
            steps_profiled=max(1, profile_steps),
            top_k=top_k,
        )
        summary["sort_by"] = sort_by
        summary["adapter_metadata"] = adapter_ctx.metadata()
        return summary
    finally:
        if adapter_ctx is not None:
            adapter_ctx.restore()
