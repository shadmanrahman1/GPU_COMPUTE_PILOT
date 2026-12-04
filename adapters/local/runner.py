"""Local and WSL2 execution adapter enforcing GPU authorization, budget deadline, and manifest validation."""

from __future__ import annotations

import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import jsonschema

from computepilot_worker.benchmark import run_aa_noise_control, run_interleaved_ab
from computepilot_worker.protocol import budget_timeout_context, redact_obj
from computepilot_worker.validation import run_validation


def _default_schema_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "schemas"


def is_wsl() -> bool:
    """Detect whether the current Linux runtime is Windows Subsystem for Linux."""
    rel = platform.release().lower()
    return "microsoft" in rel or "wsl" in rel or "WSL_DISTRO_NAME" in os.environ


def validate_manifest(
    manifest: dict[str, Any],
    schema_name: str = "plan.schema.json",
    schema_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Validate a plan, benchmark, validation, or evidence dict against schemas/*.schema.json."""
    sdir = Path(schema_dir) if schema_dir is not None else _default_schema_dir()
    schema_path = sdir / schema_name
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema not found: {schema_path}")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)
    return manifest


def run_local_plan(
    plan: dict[str, Any],
    *,
    device: str = "auto",
    schema_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Validate a benchmark plan and execute it locally/WSL honoring default-deny GPU policy and budget."""
    validate_manifest(plan, schema_name="plan.schema.json", schema_dir=schema_dir)

    target_gpu = str(plan.get("target_gpu", "cpu")).strip().lower()
    gpu_authorized = plan.get("gpu_authorized") is True
    req_device = str(device).strip().lower()

    if target_gpu not in ("cpu", "auto") and not gpu_authorized:
        raise PermissionError(
            f"Plan {plan['plan_id']!r} targets GPU {target_gpu!r} but gpu_authorized=False (default-deny)."
        )
    if (req_device == "cuda" or req_device.startswith("cuda:")) and not gpu_authorized:
        raise PermissionError(
            f"Requested CUDA device {device!r} for plan {plan['plan_id']!r} without gpu_authorized=True."
        )

    if target_gpu == "cpu" or not gpu_authorized:
        eff_device = "cpu"
    elif req_device == "auto":
        import torch

        eff_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        eff_device = device

    budget = plan.get("budget") or {}
    max_duration_sec = float(budget.get("max_duration_sec", 0.0))
    if not math.isfinite(max_duration_sec) or max_duration_sec <= 0:
        raise ValueError(f"Invalid plan budget max_duration_sec: {max_duration_sec!r}")

    wl_spec = plan["workload"]
    tolerances: dict[str, float] | None = None
    if isinstance(wl_spec, dict):
        entry = wl_spec.get("entry_module")
        if not entry:
            raise ValueError("Embedded workload must define 'entry_module' for Level 2 local execution.")
        batch_size = int(wl_spec.get("batch_size", 4))
        steps = int(wl_spec.get("steps", 10))
        warmup_steps = int(wl_spec.get("warmup_steps", 2))
        seed = int(wl_spec.get("seed", 42))
        raw_tol = wl_spec.get("scientific_tolerances")
        if isinstance(raw_tol, dict):
            parsed_tol = {str(k): float(v) for k, v in raw_tol.items() if v is not None}
            if parsed_tol:
                tolerances = parsed_tol
    else:
        entry = str(wl_spec)
        batch_size = 4
        steps = 10
        warmup_steps = 2
        seed = 42

    plan_id = str(plan["plan_id"])
    baseline_tech = str(plan["baseline_technique"])
    aa_repeats = int(plan.get("aa_noise_repeats", 2))

    with budget_timeout_context(max_duration_sec) as deadline:
        aa_result = run_aa_noise_control(
            entry,
            technique=baseline_tech,
            plan_id=plan_id,
            repeats=aa_repeats,
            device=eff_device,
            batch_size=batch_size,
            warmup_steps=warmup_steps,
            steps=steps,
            seed=seed,
            deadline=deadline,
        )

        candidate_results: list[dict[str, Any]] = []
        for cand_tech in plan["candidate_techniques"]:
            ab_res = run_interleaved_ab(
                entry,
                baseline_technique=baseline_tech,
                candidate_technique=cand_tech,
                plan_id=plan_id,
                rounds=2 if plan.get("interleaved", True) else 1,
                device=eff_device,
                batch_size=batch_size,
                warmup_steps=warmup_steps,
                steps=steps,
                seed=seed,
                deadline=deadline,
            )
            val_res = run_validation(
                entry,
                candidate_technique=cand_tech,
                baseline_technique=baseline_tech,
                run_id=ab_res["candidate_runs"][0]["run_id"],
                baseline_run_id=ab_res["baseline_runs"][0]["run_id"],
                device=eff_device,
                batch_size=batch_size,
                seed=seed,
                tolerances=tolerances,
                benchmark_ab=ab_res,
                aa_noise=aa_result,
                deadline=deadline,
            )
            candidate_results.append(
                {
                    "technique": cand_tech,
                    "benchmark": ab_res,
                    "validation": val_res,
                }
            )

    return redact_obj(
        {
            "plan_id": plan_id,
            "environment": "wsl" if is_wsl() else "local",
            "device": eff_device,
            "aa_noise": aa_result,
            "candidates": candidate_results,
        }
    )
