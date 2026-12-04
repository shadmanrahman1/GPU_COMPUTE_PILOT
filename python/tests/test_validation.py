"""Tests for G0-G5 strict validation engine and medical segmentation DSC/HD95/ASSD/NSD accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest
import torch
import torch.nn as nn

from computepilot_worker.harness import WorkloadHarness
from computepilot_worker.validation import (
    compute_assd,
    compute_dsc,
    compute_hd95,
    compute_nsd,
    evaluate_segmentation_metrics,
    run_validation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_SCHEMA = json.loads((REPO_ROOT / "schemas" / "validation.schema.json").read_text(encoding="utf-8"))


def test_segmentation_metrics_exact_math() -> None:
    gt = np.zeros((20, 20), dtype=bool)
    gt[5:15, 5:15] = True

    m_exact = evaluate_segmentation_metrics(gt, gt, tolerance=1.0)
    assert m_exact["dsc"] == pytest.approx(1.0)
    assert m_exact["hd95"] == pytest.approx(0.0)
    assert m_exact["assd"] == pytest.approx(0.0)
    assert m_exact["nsd"] == pytest.approx(1.0)

    pred_shift1 = np.zeros((20, 20), dtype=bool)
    pred_shift1[5:15, 6:16] = True
    assert compute_dsc(pred_shift1, gt) == pytest.approx(0.9)
    assert compute_hd95(pred_shift1, gt) == pytest.approx(1.0)
    assert compute_assd(pred_shift1, gt) <= 1.0
    assert compute_nsd(pred_shift1, gt, tolerance=1.0) == pytest.approx(1.0)

    pred_shift3 = np.zeros((20, 20), dtype=bool)
    pred_shift3[5:15, 8:18] = True
    assert compute_dsc(pred_shift3, gt) == pytest.approx(0.7)
    assert compute_hd95(pred_shift3, gt) == pytest.approx(3.0)
    assert compute_nsd(pred_shift3, gt, tolerance=1.0) < 0.7


def test_g0_to_g4_validation_pass_channels_last_on_monai_unet() -> None:
    wl = str(REPO_ROOT / "examples" / "monai-unet" / "workload.py")

    # Without real A/A-backed benchmark_ab, caller-supplied measured_speedup must NOT be echoed
    # and overall_status must stay provisional_candidate (never accepted).
    rep_prov = run_validation(
        wl,
        candidate_technique="channels_last",
        baseline_technique="baseline",
        run_id="run-unet-cl",
        baseline_run_id="run-unet-base",
        device="cpu",
        batch_size=2,
        seed=42,
        g3_steps=4,
        measured_speedup=9.99,
    )
    jsonschema.validate(instance=rep_prov, schema=VAL_SCHEMA)
    assert rep_prov["overall_status"] == "provisional_candidate"
    assert rep_prov["measured_speedup"] is None
    gate_map = {g["gate"]: g for g in rep_prov["gates"]}
    assert gate_map["G0"]["status"] == "pass"
    assert gate_map["G1"]["status"] == "pass"
    assert gate_map["G2"]["status"] == "pass"
    assert gate_map["G3"]["status"] == "pass"
    assert gate_map["G4"]["status"] == "pass"
    assert gate_map["G5"]["status"] == "not_evaluated"
    assert "dsc" in gate_map["G4"]["metrics"]["candidate"]

    # With real A/A-backed benchmark data exceeding noise floor, overall_status is accepted
    rep_acc = run_validation(
        wl,
        candidate_technique="channels_last",
        baseline_technique="baseline",
        run_id="run-unet-cl-acc",
        baseline_run_id="run-unet-base",
        device="cpu",
        batch_size=2,
        seed=42,
        g3_steps=4,
        benchmark_ab={
            "baseline_runs": [
                {"run_id": "b1", "status": "completed", "step_latency_median_ms": 20.0},
                {"run_id": "b2", "status": "completed", "step_latency_median_ms": 20.2},
            ],
            "candidate_runs": [
                {"run_id": "c1", "status": "completed", "step_latency_median_ms": 15.0},
                {"run_id": "c2", "status": "completed", "step_latency_median_ms": 15.0},
            ],
            "aa_noise_cv_pct": 0.7,
        },
        aa_noise={
            "aa_noise_cv_pct": 0.7,
            "runs": [
                {"run_id": "aa1", "status": "completed"},
                {"run_id": "aa2", "status": "completed"},
            ],
        },
    )
    jsonschema.validate(instance=rep_acc, schema=VAL_SCHEMA)
    assert rep_acc["overall_status"] == "accepted"
    assert rep_acc["measured_speedup"] == pytest.approx(20.1 / 15.0, abs=1e-3)
    assert {g["gate"]: g for g in rep_acc["gates"]}["G5"]["status"] == "pass"


def test_g0_to_g3_validation_on_ddpm_and_strict_tolerance_fail() -> None:
    wl = str(REPO_ROOT / "examples" / "conditional-ddpm" / "workload.py")
    rep_ok = run_validation(
        wl,
        candidate_technique="channels_last",
        baseline_technique="baseline",
        device="cpu",
        batch_size=2,
        g3_steps=3,
        measured_speedup=1.05,
    )
    jsonschema.validate(instance=rep_ok, schema=VAL_SCHEMA)
    assert rep_ok["overall_status"] == "provisional_candidate"
    assert rep_ok["measured_speedup"] is None
    gate_map = {g["gate"]: g for g in rep_ok["gates"]}
    assert gate_map["G4"]["status"] == "not_evaluated"

    # Trigger failure at G1 -> subsequent gates G2..G5 must be skipped
    rep_fail = run_validation(
        wl,
        candidate_technique="amp_bf16",
        baseline_technique="baseline",
        device="cpu",
        batch_size=2,
        g3_steps=3,
        measured_speedup=1.20,
        tolerances={"max_forward_rel_l2": 1e-9, "min_forward_cosine": 0.999999999},
    )
    jsonschema.validate(instance=rep_fail, schema=VAL_SCHEMA)
    assert rep_fail["overall_status"] == "rejected"
    assert rep_fail["measured_speedup"] is None
    fail_map = {g["gate"]: g for g in rep_fail["gates"]}
    assert fail_map["G1"]["status"] == "fail"
    for skipped_g in ("G2", "G3", "G4", "G5"):
        assert fail_map[skipped_g]["status"] == "skipped"


def test_g2_grad_key_mismatch_and_g4_empty_dict_not_evaluated() -> None:
    class _EmptySciHarness(WorkloadHarness):
        def build_model(self, device):
            return nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2)).to(device)

        def get_fixed_batch(self, batch_size, seed, device):
            g = torch.Generator(device="cpu").manual_seed(seed)
            return {"x": torch.randn(batch_size, 4, generator=g).to(device)}

        def train_step(self, model, optimizer, batch, adapter_ctx=None):
            x = batch["x"]
            out = model(x)
            loss = out.pow(2).mean()
            if adapter_ctx is not None:
                adapter_ctx.backward_and_step(loss, optimizer)
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            return {"loss": loss, "output": out}

        def evaluate_scientific(self, model, device):
            return {}

    rep_empty = run_validation(_EmptySciHarness(), candidate_technique="baseline", device="cpu", g3_steps=2)
    gmap = {g["gate"]: g for g in rep_empty["gates"]}
    assert gmap["G4"]["status"] == "not_evaluated"
    assert rep_empty["overall_status"] == "provisional_candidate"

    class _MismatchGradHarness(_EmptySciHarness):
        def train_step(self, model, optimizer, batch, adapter_ctx=None):
            x = batch["x"]
            out = model(x)
            # Freeze layer 0 only when channels_last flag is active to simulate mismatched grad keys
            if adapter_ctx is not None and adapter_ctx.channels_last:
                model[0].weight.requires_grad_(False)
            loss = out.pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            return {"loss": loss, "output": out}

    rep_mismatch = run_validation(
        _MismatchGradHarness(),
        candidate_technique="channels_last",
        device="cpu",
        g3_steps=2,
    )
    mmap = {g["gate"]: g for g in rep_mismatch["gates"]}
    assert mmap["G2"]["status"] == "fail"
    assert mmap["G3"]["status"] == "skipped"
    assert mmap["G4"]["status"] == "skipped"
    assert rep_mismatch["overall_status"] == "rejected"
