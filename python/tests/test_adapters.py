"""Tests for local/WSL runner, Colab & Kaggle bundle export + SHA-256 verification, and Modal guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.colab.exporter import (
    export_bundle as export_colab_bundle,
    sign_evidence_record,
    verify_and_load_evidence as verify_colab_evidence,
)
from adapters.kaggle.exporter import (
    export_bundle as export_kaggle_bundle,
    verify_and_load_evidence as verify_kaggle_evidence,
)
from adapters._bundle_common import compute_evidence_sha256
from adapters.local.runner import run_local_plan, validate_manifest
from adapters.modal.modal_adapter import (
    BudgetExceededError,
    CloudSpendNotAuthorizedError,
    ModalAdapter,
    ModalRunnerConfig,
    estimate_cost_usd,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIGEST_HEX = "c4844f6790f2f2bb6c1cab960fcb59c8aa700636bdcc68682cb284082abe73be"


def test_local_sample_plan_validation_and_execution() -> None:
    plan = json.loads((REPO_ROOT / "benchmarks" / "fixtures" / "sample_plan.json").read_text(encoding="utf-8"))
    validate_manifest(plan, schema_name="plan.schema.json")

    # Make fast for unit test
    fast_plan = json.loads(json.dumps(plan))
    fast_plan["workload"]["entry_module"] = str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")
    fast_plan["workload"]["steps"] = 3
    fast_plan["workload"]["warmup_steps"] = 1
    fast_plan["workload"]["batch_size"] = 2
    fast_plan["candidate_techniques"] = ["channels_last"]

    res = run_local_plan(fast_plan, device="cpu")
    assert res["plan_id"] == fast_plan["plan_id"]
    assert res["aa_noise"]["aa_noise_cv_pct"] >= 0.0
    val = res["candidates"][0]["validation"]
    assert val["overall_status"] in ("provisional_candidate", "rejected")
    assert val["overall_status"] != "accepted"
    gate_map = {g["gate"]: g for g in val["gates"]}
    assert gate_map["G4"]["status"] == "not_evaluated"

    # Verify scientific_tolerances are forwarded (impossible max_loss_drift_pct=0.0 triggers G3 fail)
    strict_plan = json.loads(json.dumps(fast_plan))
    strict_plan["candidate_techniques"] = ["amp_bf16"]
    strict_plan["workload"]["scientific_tolerances"] = {"max_loss_drift_pct": 0.0}
    strict_res = run_local_plan(strict_plan, device="cpu")
    strict_gates = {g["gate"]: g for g in strict_res["candidates"][0]["validation"]["gates"]}
    assert strict_gates["G1"]["status"] == "fail" or strict_gates["G3"]["status"] == "fail"

    # Default-deny GPU guard
    gpu_plan = json.loads(json.dumps(fast_plan))
    gpu_plan["target_gpu"] = "ampere"
    gpu_plan["gpu_authorized"] = False
    with pytest.raises(PermissionError):
        run_local_plan(gpu_plan)

    # Budget deadline guard
    expired_plan = json.loads(json.dumps(fast_plan))
    expired_plan["budget"]["max_duration_sec"] = 0.0001
    with pytest.raises(TimeoutError):
        run_local_plan(expired_plan, device="cpu")


def test_colab_and_kaggle_bundle_export_and_sha256_verification(tmp_path: Path) -> None:
    plan = json.loads((REPO_ROOT / "benchmarks" / "fixtures" / "sample_plan.json").read_text(encoding="utf-8"))

    colab_dir = tmp_path / "colab_bundle"
    c_paths = export_colab_bundle(plan, colab_dir)
    assert c_paths["plan_path"].exists()
    assert c_paths["script_path"].exists()
    assert c_paths["notebook_path"].exists()
    script_txt = c_paths["script_path"].read_text(encoding="utf-8")
    assert "gpu_authorized" in script_txt
    assert "max_duration_sec" in script_txt
    assert "speedup = None" in script_txt
    assert "run_aa_noise_control" in script_txt

    # Execute generated run_benchmark.py in isolated environment (no computepilot_worker on PYTHONPATH)
    import subprocess
    import sys
    import os

    clean_env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")}
    proc = subprocess.run(
        [sys.executable, str(c_paths["script_path"])],
        cwd=str(c_paths["bundle_dir"]),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    ev_loaded = verify_colab_evidence(c_paths["bundle_dir"] / "evidence.json")
    assert ev_loaded["speedup"] is None
    assert ev_loaded["status"] == "provisional"
    assert isinstance(ev_loaded["environment_fingerprint"], str) and len(ev_loaded["environment_fingerprint"]) == 64

    nb = json.loads(c_paths["notebook_path"].read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 3

    kaggle_dir = tmp_path / "kaggle_bundle"
    k_paths = export_kaggle_bundle(plan, kaggle_dir)
    assert k_paths["notebook_path"].exists()

    # Secret embedding refusal (both keys and string values)
    bad_plan = dict(plan)
    bad_plan["api_key"] = "secret_value_should_fail"
    with pytest.raises(ValueError):
        export_colab_bundle(bad_plan, tmp_path / "bad_bundle_key")

    bad_val_plan = json.loads(json.dumps(plan))
    bad_val_plan["workload"]["description"] = "Leak sk-1234567890abcdefghijklmnop here"
    with pytest.raises(ValueError):
        export_colab_bundle(bad_val_plan, tmp_path / "bad_bundle_val")

    bad_modal_val = json.loads(json.dumps(plan))
    bad_modal_val["workload"]["description"] = "MODAL_TOKEN=tok_secret_value_123"
    with pytest.raises(ValueError):
        export_kaggle_bundle(bad_modal_val, tmp_path / "bad_bundle_modal")

    # Protected path export refusal
    with pytest.raises(PermissionError):
        export_colab_bundle(plan, REPO_ROOT / "eval" / "blocked_bundle")

    # Shared canonical digest vector matching Rust pilot_knowledge::compute_evidence_sha256
    shared_vec = {
        "evidence_id": "ev-shared-vector-001",
        "workload": "monai_unet_3d",
        "gpu_architecture": "ada",
        "gpu_model": "NVIDIA L4",
        "precision": "bf16",
        "technique": "amp_bf16+channels_last",
        "status": "validated",
        "baseline_run_id": "run-base-001",
        "candidate_run_id": "run-cand-001",
        "source_commit": "0123456789abcdef",
        "environment_fingerprint": "a3b2c1d0e4f567890123456789abcdef0123456789abcdef0123456789abcdef",
        "speedup": 1.42,
        "quality_gate": {
            "g4_dsc_drop": 0.002,
            "overall_status": "accepted",
        },
        "created_at": "2026-12-04T12:00:00Z",
    }
    assert compute_evidence_sha256(shared_vec) == SHARED_DIGEST_HEX
    # Lifecycle status invalidation preserves canonical digest
    invalidated_vec = dict(shared_vec)
    invalidated_vec["status"] = "invalidated"
    assert compute_evidence_sha256(invalidated_vec) == SHARED_DIGEST_HEX

    # Scientific-notation float (1e-06) in quality_gate matches Rust compute_evidence_sha256
    sci_vec = dict(shared_vec)
    sci_vec["quality_gate"] = {
        "g1_forward_rel_l2": 1e-06,
        "g4_dsc_drop": 0.002,
        "overall_status": "accepted",
    }
    assert (
        compute_evidence_sha256(sci_vec)
        == "e0ef79774ce0ae930b1c80beaf671d05f88665030b613d6e617ffd57cf4a0e77"
    )

    # Lossless 15-sig-digit scientific notation distinguishes 1e-10 vs 2e-10
    tiny_a = dict(shared_vec)
    tiny_a["quality_gate"] = {"g1_forward_rel_l2": 1e-10, "overall_status": "accepted"}
    tiny_b = dict(shared_vec)
    tiny_b["quality_gate"] = {"g1_forward_rel_l2": 2e-10, "overall_status": "accepted"}
    dig_1e10 = compute_evidence_sha256(tiny_a)
    dig_2e10 = compute_evidence_sha256(tiny_b)
    assert dig_1e10 == "ed2062b15a06037ce1a56ef9bccb54e9512d5c374fb60f5c0704bcee07a870c7"
    assert dig_2e10 == "a5cf6ed94a7f3faa699fa69893c443ccd52d05b862af6ceddbaf0a094a78b6c5"
    assert dig_1e10 != dig_2e10

    # sign_evidence_record redacts secrets BEFORE computing content_sha256
    dirty_ev = dict(shared_vec)
    dirty_ev["quality_gate"] = {
        "overall_status": "accepted",
        "api_key": "secret_value_should_be_redacted",
        "note": "Bearer secret_bearer_token_123456",
    }
    signed_clean = sign_evidence_record(dirty_ev)
    assert signed_clean["quality_gate"]["api_key"] == "[REDACTED]"
    assert signed_clean["quality_gate"]["note"] == "[REDACTED]"
    clean_ev_path = tmp_path / "evidence_redacted.json"
    clean_ev_path.write_text(json.dumps(signed_clean, indent=2), encoding="utf-8")
    verified_clean = verify_colab_evidence(clean_ev_path)
    assert verified_clean["content_sha256"] == signed_clean["content_sha256"]

    # Signed evidence roundtrip + tamper rejection (string hex environment_fingerprint)
    signed = sign_evidence_record(shared_vec)
    ev_path = tmp_path / "evidence.json"
    ev_path.write_text(json.dumps(signed, indent=2), encoding="utf-8")

    loaded = verify_colab_evidence(ev_path)
    assert loaded["evidence_id"] == "ev-shared-vector-001"
    assert verify_kaggle_evidence(ev_path)["speedup"] == 1.42

    # Dict environment_fingerprint rejected
    dict_fp = dict(shared_vec)
    dict_fp["environment_fingerprint"] = {"platform": "colab"}
    ev_path.write_text(json.dumps(sign_evidence_record(dict_fp), indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="hex SHA-256 string"):
        verify_colab_evidence(ev_path)

    # Tamper speedup and verify rejection
    tampered = dict(signed)
    tampered["speedup"] = 9.99
    ev_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        verify_colab_evidence(ev_path)


def test_modal_adapter_dry_run_and_budget_guards() -> None:
    plan = json.loads((REPO_ROOT / "benchmarks" / "fixtures" / "sample_plan.json").read_text(encoding="utf-8"))
    plan["budget"]["max_cost_usd"] = 1.0
    plan["budget"]["max_duration_sec"] = 45

    assert estimate_cost_usd("T4", 3600) == pytest.approx(0.59, rel=1e-4)

    adapter = ModalAdapter(ModalRunnerConfig(gpu_type="T4", timeout_sec=300, max_cost_usd=1.0))
    dry = adapter.submit(plan)
    assert dry["executed"] is False
    assert dry["mode"] == "dry_run"
    assert dry["timeout_sec"] == 45.0
    assert "timeout=45," in dry["modal_template"]
    assert "modal.App" in dry["modal_template"]

    # Refusal when dry_run=False without authorize_cloud_spend=True
    with pytest.raises(CloudSpendNotAuthorizedError):
        adapter.submit(plan, dry_run=False, authorize_cloud_spend=False)

    # Refusal when dry_run=False, authorize_cloud_spend=True, but plan gpu_authorized=False
    with pytest.raises(CloudSpendNotAuthorizedError):
        adapter.submit(plan, dry_run=False, authorize_cloud_spend=True)

    # Budget exceedance guard
    tight_plan = json.loads(json.dumps(plan))
    tight_plan["budget"]["max_duration_sec"] = 300
    tight_plan["budget"]["max_cost_usd"] = 0.01
    h100_adapter = ModalAdapter(ModalRunnerConfig(gpu_type="H100", timeout_sec=300, max_cost_usd=5.0))
    with pytest.raises(BudgetExceededError):
        h100_adapter.submit(tight_plan)


def test_bundle_symlink_dotdot_traversal_and_runner_cost_and_redaction(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys
    from adapters._bundle_common import assert_path_writable

    # 1. Symlink pointing into protected directory + `..` traversal must be denied
    eval_sub = tmp_path / "eval" / "nested"
    eval_sub.mkdir(parents=True, exist_ok=True)
    escape_link = tmp_path / "escape_link"
    os.symlink(eval_sub, escape_link)
    with pytest.raises(PermissionError):
        assert_path_writable(escape_link / ".." / "secret_eval.py")

    # 2. Generated run_benchmark.py rejects missing/negative max_cost_usd when gpu_authorized=True
    plan = json.loads((REPO_ROOT / "benchmarks" / "fixtures" / "sample_plan.json").read_text(encoding="utf-8"))
    bad_cost_plan = json.loads(json.dumps(plan))
    bad_cost_plan["gpu_authorized"] = True
    bad_cost_plan["target_gpu"] = "cuda"
    del bad_cost_plan["budget"]["max_cost_usd"]

    bundle_dir = tmp_path / "gpu_missing_cost_bundle"
    paths = export_colab_bundle(bad_cost_plan, bundle_dir)
    proc = subprocess.run(
        [sys.executable, str(paths["script_path"])],
        cwd=str(paths["bundle_dir"]),
        env={"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert "max_cost_usd" in proc.stderr

    # 3. Generated run_benchmark.py inline _redact_obj scrubs secrets before compute_evidence_sha256
    ns: dict[str, object] = {}
    exec(compile(paths["script_path"].read_text(encoding="utf-8"), "run_benchmark.py", "exec"), ns)
    scrubbed = ns["_redact_obj"](
        {
            "api_key": "raw_secret_value",
            "note": "leak Bearer secret_bearer_token_123456 and sk-1234567890abcdefghijklmnop",
        }
    )
    assert scrubbed["api_key"] == "[REDACTED]"
    assert "secret_bearer_token_123456" not in scrubbed["note"]
    assert "sk-1234567890abcdefghijklmnop" not in scrubbed["note"]
