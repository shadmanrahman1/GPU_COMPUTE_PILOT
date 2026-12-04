"""Tests for PyTorch profiler_summary extraction on CPU."""

from __future__ import annotations

from pathlib import Path

from computepilot_worker.profiler import profile_workload

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_profiler_summary_structure_on_cpu() -> None:
    wl = str(REPO_ROOT / "examples" / "vanilla-ddpm" / "workload.py")
    summary = profile_workload(
        wl,
        technique="baseline",
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        profile_steps=2,
        seed=42,
        top_k=8,
    )
    assert summary["device"] == "cpu"
    assert summary["steps_profiled"] == 2
    assert len(summary["top_operators"]) > 0
    first_op = summary["top_operators"][0]
    for key in ("name", "category", "count", "self_cpu_time_ms", "cpu_time_ms", "pct_total"):
        assert key in first_op

    cvo = summary["compute_vs_overhead"]
    assert cvo["total_cpu_time_ms"] > 0
    assert 0.0 <= cvo["compute_pct"] <= 100.0
    assert 0.0 <= cvo["overhead_pct"] <= 100.0
    assert isinstance(summary["detected_bottlenecks"], list)
