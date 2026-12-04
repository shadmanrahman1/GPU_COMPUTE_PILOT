"""Tests for WorkloadHarness, torch_adapter, A/A noise control, interleaved A/B, and thermal drift."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import jsonschema

from computepilot_worker.benchmark import (
    detect_thermal_drift,
    run_aa_noise_control,
    run_benchmark,
    run_interleaved_ab,
)
from computepilot_worker.harness import load_harness
from computepilot_worker.torch_adapter import configure_adapter, get_dataloader_kwargs

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCHEMA = json.loads((REPO_ROOT / "schemas" / "benchmark.schema.json").read_text(encoding="utf-8"))


def test_ddpm_and_synthetic_workloads_load_and_step() -> None:
    for rel in (
        "examples/vanilla-ddpm/workload.py",
        "examples/conditional-ddpm/workload.py",
        "examples/monai-unet/workload.py",
        "benchmarks/synthetic/tensor_workload.py",
    ):
        harness = load_harness(REPO_ROOT / rel)
        harness.seed_everything(42)
        model = harness.build_model("cpu")
        opt = harness.build_optimizer(model)
        b1 = harness.get_fixed_batch(2, seed=42, device="cpu")
        b2 = harness.get_fixed_batch(2, seed=42, device="cpu")
        # Determinism check across identical seed
        first_key = next(iter(b1))
        assert (b1[first_key] == b2[first_key]).all()
        out = harness.train_step(model, opt, b1)
        assert "loss" in out and "output" in out
        assert out["loss"].isfinite().all()


def test_benchmark_ddpm_baseline_schema_and_cpu_nulls() -> None:
    wl = str(REPO_ROOT / "examples" / "vanilla-ddpm" / "workload.py")
    res = run_benchmark(
        wl,
        technique="baseline",
        plan_id="plan-test-ddpm",
        run_id="run-ddpm-0",
        role="baseline",
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=4,
    )
    jsonschema.validate(instance=res, schema=BENCH_SCHEMA)
    assert res["status"] == "completed"
    assert res["step_latency_median_ms"] > 0
    assert res["step_latency_p95_ms"] >= res["step_latency_median_ms"]
    assert res["samples_per_sec"] > 0
    assert res["peak_vram_allocated_mb"] is None
    assert res["peak_vram_reserved_mb"] is None
    assert all(v is None for v in res["gpu_telemetry"].values())


def test_aa_noise_control_and_interleaved_ab_candidates() -> None:
    wl = str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    aa = run_aa_noise_control(
        wl,
        technique="baseline",
        plan_id="plan-aa",
        repeats=2,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=4,
    )
    assert aa["repeats"] == 2
    assert aa["aa_noise_cv_pct"] >= 0.0
    for run in aa["runs"]:
        jsonschema.validate(instance=run, schema=BENCH_SCHEMA)

    ab_cl = run_interleaved_ab(
        wl,
        baseline_technique="baseline",
        candidate_technique="channels_last",
        plan_id="plan-ab-cl",
        rounds=2,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=4,
    )
    assert ab_cl["sequence"] == ["A", "B", "A", "B"]
    assert ab_cl["measured_speedup"] > 0
    for run in ab_cl["runs"]:
        jsonschema.validate(instance=run, schema=BENCH_SCHEMA)

    ab_pf = run_interleaved_ab(
        wl,
        baseline_technique="baseline",
        candidate_technique="dataloader_prefetch",
        plan_id="plan-ab-pf",
        rounds=1,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=3,
    )
    assert ab_pf["candidate_runs"][0]["status"] == "completed"


def test_adapter_fallbacks_and_dataloader_kwargs() -> None:
    dl_cpu = get_dataloader_kwargs({"technique": "dataloader_prefetch", "num_workers": 4}, device="cpu")
    assert dl_cpu["num_workers"] == 4
    assert dl_cpu["persistent_workers"] is True
    assert dl_cpu["prefetch_factor"] == 2
    assert dl_cpu["pin_memory"] is False

    dl_cuda = get_dataloader_kwargs({"technique": "dataloader_prefetch"}, device="cuda")
    assert dl_cuda["pin_memory"] is True
    assert dl_cuda["non_blocking"] is True

    harness = load_harness(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    model = harness.build_model("cpu")
    _, ctx_fp16 = configure_adapter(model, "amp_fp16+tf32+fused_adamw", "cpu")
    meta = ctx_fp16.metadata()
    assert len(meta["fallback_notes"]) >= 3

    # Test torch_compile with fast aot_eager backend on CPU
    model2 = harness.build_model("cpu")
    compiled_m, ctx_comp = configure_adapter(
        model2,
        {"technique": "torch_compile", "compile_backend": "aot_eager"},
        "cpu",
    )
    opt = harness.build_optimizer(compiled_m)
    batch = harness.get_fixed_batch(2, seed=42, device="cpu")
    ctx_comp.run_step(lambda: harness.train_step(compiled_m, opt, batch, ctx_comp))
    assert ctx_comp.compile_time_sec >= 0.0


def test_thermal_drift_detection_and_run_invalidation() -> None:
    drifted, reason = detect_thermal_drift(
        {"clock_sm_mhz_start": 1500.0, "clock_sm_mhz_end": 1200.0, "temperature_c": 70.0},
        max_sm_clock_drop_pct=10.0,
        max_temperature_c=85.0,
    )
    assert drifted is True
    assert "20.00%" in (reason or "")

    temp_drift, _ = detect_thermal_drift(
        {"clock_sm_mhz_start": 1500.0, "clock_sm_mhz_end": 1480.0, "temperature_c": 90.0},
        max_sm_clock_drop_pct=10.0,
        max_temperature_c=85.0,
    )
    assert temp_drift is True

    calls = {"n": 0}

    def fake_sampler(_dev):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "utilization_pct": 95.0,
                "temperature_c": 65.0,
                "power_w": 180.0,
                "clock_sm_mhz_start": 1600.0,
                "clock_sm_mhz_end": 1600.0,
            }
        return {
            "utilization_pct": 95.0,
            "temperature_c": 88.0,
            "power_w": 180.0,
            "clock_sm_mhz_start": 1300.0,
            "clock_sm_mhz_end": 1300.0,
        }

    wl = str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    res = run_benchmark(
        wl,
        technique="baseline",
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=2,
        telemetry_sampler=fake_sampler,
    )
    jsonschema.validate(instance=res, schema=BENCH_SCHEMA)
    assert res["status"] == "invalid_thermal_drift"


def test_interleaved_ab_excludes_thermal_drift_and_creates_unique_run_ids() -> None:
    wl = str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")

    def drift_on_candidate(dev):
        # Always report high temp -> invalid_thermal_drift
        return {
            "utilization_pct": 95.0,
            "temperature_c": 92.0,
            "power_w": 180.0,
            "clock_sm_mhz_start": 1600.0,
            "clock_sm_mhz_end": 1600.0,
        }

    ab_drifted = run_interleaved_ab(
        wl,
        baseline_technique="baseline",
        candidate_technique="channels_last",
        plan_id="plan-drift-test",
        rounds=1,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=2,
        telemetry_sampler=drift_on_candidate,
    )
    assert ab_drifted["measured_speedup"] is None
    assert len(ab_drifted["excluded_run_ids"]) == 2

    ab1 = run_interleaved_ab(
        wl,
        baseline_technique="baseline",
        candidate_technique="channels_last",
        plan_id="plan-uniq",
        rounds=1,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=2,
    )
    ab2 = run_interleaved_ab(
        wl,
        baseline_technique="baseline",
        candidate_technique="dataloader_prefetch",
        plan_id="plan-uniq",
        rounds=1,
        device="cpu",
        batch_size=2,
        warmup_steps=1,
        steps=2,
    )
    ids1 = {r["run_id"] for r in ab1["runs"]}
    ids2 = {r["run_id"] for r in ab2["runs"]}
    assert ids1.isdisjoint(ids2)


def test_tf32_isolation_and_applied_technique_recording() -> None:
    import torch

    harness = load_harness(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    model = harness.build_model("cpu")

    # On CPU, amp_fp16+tf32 falls back to baseline in applied_technique
    _, ctx_cpu = configure_adapter(model, "amp_fp16+tf32", "cpu")
    assert ctx_cpu.applied_technique == "baseline"
    assert ctx_cpu.metadata()["applied_technique"] == "baseline"

    # Simulate CUDA TF32 configuration & verify restore() restores prior global flags
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        # Directly test configure_adapter with cuda device type check mocked via AdapterContext
        _, ctx = configure_adapter(model, "baseline", "cpu")
        ctx._saved_tf32_state = (False, False, "highest")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        with ctx:
            assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.set_float32_matmul_precision(prev_prec)


def test_technique_aliases_and_tf32_setup_failure_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from computepilot_worker.torch_adapter import parse_technique_spec

    canon1, flags1, _ = parse_technique_spec("bf16_tensor_core+tf32_matmul")
    assert canon1 == "amp_bf16+tf32"
    assert flags1 == ["amp_bf16", "tf32"]

    canon2, flags2, _ = parse_technique_spec("fp16_amp")
    assert canon2 == "amp_fp16"
    assert flags2 == ["amp_fp16"]

    harness = load_harness(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    model = harness.build_model("cpu")

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        # Simulate a CUDA device path where TF32 mutates flags and a subsequent step raises
        orig_device = torch.device

        class _FakeCudaDevice:
            type = "cuda"

            def __str__(self) -> str:
                return "cuda:0"

        monkeypatch.setattr(torch, "device", lambda _d: _FakeCudaDevice())
        monkeypatch.setattr(
            torch.amp,
            "GradScaler",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom during amp_fp16 setup")),
        )

        with pytest.raises(RuntimeError, match="boom during amp_fp16 setup"):
            configure_adapter(model, "tf32_matmul+fp16_amp", "cuda")

        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        monkeypatch.setattr(torch, "device", orig_device)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.set_float32_matmul_precision(prev_prec)
