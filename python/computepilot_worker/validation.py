"""Deterministic G0-G4 validation engine and medical image quality metrics (DSC, HD95, ASSD, NSD)."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from computepilot_worker.harness import WorkloadHarness, load_harness
from computepilot_worker.torch_adapter import configure_adapter


def _binary_erode_cross(mask: np.ndarray) -> np.ndarray:
    """Exact 4-connected (2D) / 6-connected (3D) binary erosion with zero boundary padding."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim == 0 or not np.any(arr):
        return np.zeros_like(arr, dtype=bool)
    padded = np.pad(arr, pad_width=1, mode="constant", constant_values=False)
    eroded = arr.copy()
    for axis in range(arr.ndim):
        s_prev = [slice(1, -1)] * arr.ndim
        s_next = [slice(1, -1)] * arr.ndim
        s_prev[axis] = slice(0, -2)
        s_next[axis] = slice(2, None)
        eroded &= padded[tuple(s_prev)] & padded[tuple(s_next)]
    return eroded


def extract_surface_voxels(mask: np.ndarray) -> np.ndarray:
    """Extract foreground surface boundary voxels using cross-connectivity erosion."""
    arr = np.asarray(mask, dtype=bool)
    return arr ^ _binary_erode_cross(arr)


def _directed_surface_distances(
    surface_a: np.ndarray,
    surface_b: np.ndarray,
    spacing: Sequence[float] | None = None,
    chunk_size: int = 1024,
) -> np.ndarray:
    """Compute exact minimum Euclidean distance from each voxel in surface_a to surface_b."""
    pts_a = np.argwhere(surface_a).astype(np.float64)
    pts_b = np.argwhere(surface_b).astype(np.float64)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return np.empty((0,), dtype=np.float64)

    if spacing is not None:
        sp = np.asarray(spacing, dtype=np.float64)
        pts_a = pts_a * sp[None, :]
        pts_b = pts_b * sp[None, :]

    min_dists = np.empty((len(pts_a),), dtype=np.float64)
    for start in range(0, len(pts_a), chunk_size):
        chunk = pts_a[start : start + chunk_size]
        diff = chunk[:, None, :] - pts_b[None, :, :]
        dist_sq = np.sum(diff * diff, axis=-1)
        min_dists[start : start + chunk_size] = np.sqrt(np.min(dist_sq, axis=1))
    return min_dists


def compute_dsc(pred_mask: np.ndarray | torch.Tensor, gt_mask: np.ndarray | torch.Tensor) -> float:
    """Compute Dice Similarity Coefficient (DSC) for binary masks."""
    p = np.asarray(pred_mask.detach().cpu().numpy() if isinstance(pred_mask, torch.Tensor) else pred_mask, dtype=bool)
    g = np.asarray(gt_mask.detach().cpu().numpy() if isinstance(gt_mask, torch.Tensor) else gt_mask, dtype=bool)
    p_sum = int(np.sum(p))
    g_sum = int(np.sum(g))
    if p_sum == 0 and g_sum == 0:
        return 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0
    inter = int(np.sum(p & g))
    return float((2.0 * inter) / (p_sum + g_sum))


def compute_hd95(
    pred_mask: np.ndarray | torch.Tensor,
    gt_mask: np.ndarray | torch.Tensor,
    spacing: Sequence[float] | None = None,
) -> float:
    """Compute 95th-percentile symmetric Hausdorff Distance (HD95)."""
    p = np.asarray(pred_mask.detach().cpu().numpy() if isinstance(pred_mask, torch.Tensor) else pred_mask, dtype=bool)
    g = np.asarray(gt_mask.detach().cpu().numpy() if isinstance(gt_mask, torch.Tensor) else gt_mask, dtype=bool)
    p_any, g_any = bool(np.any(p)), bool(np.any(g))
    if not p_any and not g_any:
        return 0.0
    if not p_any or not g_any:
        return float("inf")

    s_p = extract_surface_voxels(p)
    s_g = extract_surface_voxels(g)
    d_pg = _directed_surface_distances(s_p, s_g, spacing=spacing)
    d_gp = _directed_surface_distances(s_g, s_p, spacing=spacing)
    all_d = np.concatenate([d_pg, d_gp])
    return float(np.percentile(all_d, 95))


def compute_assd(
    pred_mask: np.ndarray | torch.Tensor,
    gt_mask: np.ndarray | torch.Tensor,
    spacing: Sequence[float] | None = None,
) -> float:
    """Compute Average Symmetric Surface Distance (ASSD)."""
    p = np.asarray(pred_mask.detach().cpu().numpy() if isinstance(pred_mask, torch.Tensor) else pred_mask, dtype=bool)
    g = np.asarray(gt_mask.detach().cpu().numpy() if isinstance(gt_mask, torch.Tensor) else gt_mask, dtype=bool)
    p_any, g_any = bool(np.any(p)), bool(np.any(g))
    if not p_any and not g_any:
        return 0.0
    if not p_any or not g_any:
        return float("inf")

    s_p = extract_surface_voxels(p)
    s_g = extract_surface_voxels(g)
    d_pg = _directed_surface_distances(s_p, s_g, spacing=spacing)
    d_gp = _directed_surface_distances(s_g, s_p, spacing=spacing)
    total_pts = len(d_pg) + len(d_gp)
    if total_pts == 0:
        return 0.0
    return float((np.sum(d_pg) + np.sum(d_gp)) / total_pts)


def compute_nsd(
    pred_mask: np.ndarray | torch.Tensor,
    gt_mask: np.ndarray | torch.Tensor,
    tolerance: float = 1.0,
    spacing: Sequence[float] | None = None,
) -> float:
    """Compute Normalized Surface Dice (NSD) within `tolerance` distance."""
    p = np.asarray(pred_mask.detach().cpu().numpy() if isinstance(pred_mask, torch.Tensor) else pred_mask, dtype=bool)
    g = np.asarray(gt_mask.detach().cpu().numpy() if isinstance(gt_mask, torch.Tensor) else gt_mask, dtype=bool)
    p_any, g_any = bool(np.any(p)), bool(np.any(g))
    if not p_any and not g_any:
        return 1.0
    if not p_any or not g_any:
        return 0.0

    s_p = extract_surface_voxels(p)
    s_g = extract_surface_voxels(g)
    d_pg = _directed_surface_distances(s_p, s_g, spacing=spacing)
    d_gp = _directed_surface_distances(s_g, s_p, spacing=spacing)
    total_pts = len(d_pg) + len(d_gp)
    if total_pts == 0:
        return 1.0
    within = int(np.sum(d_pg <= tolerance)) + int(np.sum(d_gp <= tolerance))
    return float(within / total_pts)


def evaluate_segmentation_metrics(
    pred_mask: np.ndarray | torch.Tensor,
    gt_mask: np.ndarray | torch.Tensor,
    tolerance: float = 1.0,
    spacing: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute DSC, HD95, ASSD, and NSD for a binary segmentation prediction vs ground truth."""
    return {
        "dsc": round(compute_dsc(pred_mask, gt_mask), 6),
        "hd95": round(compute_hd95(pred_mask, gt_mask, spacing=spacing), 6),
        "assd": round(compute_assd(pred_mask, gt_mask, spacing=spacing), 6),
        "nsd": round(compute_nsd(pred_mask, gt_mask, tolerance=tolerance, spacing=spacing), 6),
    }


def _cosine_and_l2(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float, float]:
    af = a.detach().to(dtype=torch.float64).contiguous().reshape(-1)
    bf = b.detach().to(dtype=torch.float64).contiguous().reshape(-1)
    if af.numel() == 0:
        return 1.0, 0.0, 0.0
    norm_a = torch.linalg.norm(af)
    norm_b = torch.linalg.norm(bf)
    if norm_a == 0 and norm_b == 0:
        cos_sim = 1.0
    elif norm_a == 0 or norm_b == 0:
        cos_sim = 0.0
    else:
        cos_sim = float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    diff = af - bf
    rel_l2 = float((torch.linalg.norm(diff) / (norm_a + 1e-12)).item())
    max_abs = float(torch.max(torch.abs(diff)).item())
    return cos_sim, rel_l2, max_abs


def _default_tolerances(candidate_technique: str) -> dict[str, float]:
    is_reduced = any(k in candidate_technique for k in ("amp_fp16", "fp16_amp", "amp_bf16", "bf16_tensor_core", "tf32"))
    return {
        "min_forward_cosine": 0.995 if is_reduced else 0.9999,
        "max_forward_rel_l2": 0.05 if is_reduced else 1e-3,
        "min_grad_cosine": 0.99 if is_reduced else 0.9995,
        "max_grad_rel_l2": 0.1 if is_reduced else 2e-3,
        "max_grad_norm_ratio": 5.0,
        "max_loss_drift_pct": 5.0 if is_reduced else 0.5,
        "max_dsc_drop": 0.01,
        "max_hd95_increase": 1.0,
        "max_assd_increase": 0.5,
        "max_nsd_drop": 0.02,
    }


def _build_fresh_pair(
    harness: WorkloadHarness,
    technique: str | list[str] | dict[str, Any],
    dev: torch.device,
    seed: int,
    batch_size: int,
) -> tuple[torch.nn.Module, torch.optim.Optimizer, Any, Any]:
    harness.seed_everything(seed)
    model = harness.build_model(dev)
    model, ctx = configure_adapter(model, technique, dev)
    optimizer = harness.build_optimizer(model, technique_cfg={"technique": ctx.technique})
    batch = harness.get_fixed_batch(batch_size, seed=seed, device=dev)
    return model, optimizer, batch, ctx


def _extract_grad_map(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        clean_name = name.replace("_orig_mod.", "")
        if param.grad is not None:
            grads[clean_name] = param.grad.detach().clone()
    return grads


def _append_skipped(gates: list[dict[str, Any]], gate_names: Sequence[str], failed_gate: str) -> None:
    for g in gate_names:
        gates.append(
            {
                "gate": g,
                "status": "skipped",
                "metrics": {},
                "message": f"Skipped because {failed_gate} failed.",
            }
        )


def _check_deadline(deadline: float | None, stage: str) -> None:
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError(f"Validation exceeded max_duration_sec budget ({stage}).")


def _evaluate_g5(
    benchmark_ab: dict[str, Any] | None,
    aa_noise: dict[str, Any] | None,
    min_speedup_pct: float,
    max_aa_noise_cv_pct: float,
) -> tuple[dict[str, Any], float | None]:
    if not isinstance(benchmark_ab, dict):
        return (
            {
                "gate": "G5",
                "status": "not_evaluated",
                "metrics": {},
                "message": "G5 not evaluated: no real A/A-backed interleaved benchmark data provided.",
            },
            None,
        )

    base_runs = [r for r in benchmark_ab.get("baseline_runs", []) if isinstance(r, dict) and r.get("status") == "completed"]
    cand_runs = [r for r in benchmark_ab.get("candidate_runs", []) if isinstance(r, dict) and r.get("status") == "completed"]
    if not base_runs or not cand_runs:
        return (
            {
                "gate": "G5",
                "status": "fail",
                "metrics": {"valid_baseline_runs": len(base_runs), "valid_candidate_runs": len(cand_runs)},
                "message": "G5 failed: no valid completed baseline/candidate runs available.",
            },
            None,
        )

    b_meds = [float(r["step_latency_median_ms"]) for r in base_runs if r.get("step_latency_median_ms") is not None]
    c_meds = [float(r["step_latency_median_ms"]) for r in cand_runs if r.get("step_latency_median_ms") is not None]
    if not b_meds or not c_meds:
        return (
            {
                "gate": "G5",
                "status": "fail",
                "metrics": {},
                "message": "G5 failed: missing step_latency_median_ms in benchmark runs.",
            },
            None,
        )

    b_mean = float(np.mean(np.asarray(b_meds, dtype=np.float64)))
    c_mean = float(np.mean(np.asarray(c_meds, dtype=np.float64)))
    if not (math.isfinite(b_mean) and math.isfinite(c_mean) and b_mean > 0 and c_mean > 0):
        return (
            {
                "gate": "G5",
                "status": "fail",
                "metrics": {},
                "message": "G5 failed: non-positive or non-finite median latencies.",
            },
            None,
        )

    real_speedup = round(b_mean / c_mean, 4)
    speedup_pct = (real_speedup - 1.0) * 100.0

    aa_cv: float | None = None
    if isinstance(aa_noise, dict):
        valid_aa = [r for r in aa_noise.get("runs", []) if isinstance(r, dict) and r.get("status") == "completed"]
        raw_cv = aa_noise.get("aa_noise_cv_pct")
        if len(valid_aa) >= 2 and raw_cv is not None and math.isfinite(float(raw_cv)):
            aa_cv = float(raw_cv)
    if aa_cv is None and len(base_runs) >= 2:
        raw_ab_cv = benchmark_ab.get("aa_noise_cv_pct")
        if raw_ab_cv is not None and math.isfinite(float(raw_ab_cv)):
            aa_cv = float(raw_ab_cv)

    if aa_cv is None:
        return (
            {
                "gate": "G5",
                "status": "not_evaluated",
                "metrics": {"speedup_ratio": real_speedup, "speedup_pct": round(speedup_pct, 4)},
                "message": "G5 not evaluated: A/A noise floor CV (%) unavailable.",
            },
            real_speedup,
        )

    if aa_cv > max_aa_noise_cv_pct:
        return (
            {
                "gate": "G5",
                "status": "fail",
                "metrics": {
                    "speedup_ratio": real_speedup,
                    "speedup_pct": round(speedup_pct, 4),
                    "aa_noise_cv_pct": round(aa_cv, 4),
                    "max_aa_noise_cv_pct": max_aa_noise_cv_pct,
                },
                "message": f"G5 failed: A/A noise CV {aa_cv:.2f}% exceeds limit {max_aa_noise_cv_pct:.2f}%.",
            },
            None,
        )

    required_pct = aa_cv + min_speedup_pct
    metrics = {
        "speedup_ratio": real_speedup,
        "speedup_pct": round(speedup_pct, 4),
        "aa_noise_cv_pct": round(aa_cv, 4),
        "required_speedup_pct": round(required_pct, 4),
    }
    if speedup_pct > required_pct:
        return (
            {
                "gate": "G5",
                "status": "pass",
                "metrics": metrics,
                "message": (
                    f"G5 speedup accepted: {speedup_pct:.2f}% ({real_speedup:.3f}x) "
                    f"> {required_pct:.2f}% (CV {aa_cv:.2f}% + margin {min_speedup_pct:.2f}%)."
                ),
            },
            real_speedup,
        )

    return (
        {
            "gate": "G5",
            "status": "fail",
            "metrics": metrics,
            "message": (
                f"G5 failed: speedup {speedup_pct:.2f}% ({real_speedup:.3f}x) "
                f"does not exceed {required_pct:.2f}% (CV {aa_cv:.2f}% + margin {min_speedup_pct:.2f}%)."
            ),
        },
        None,
    )


def run_validation(
    workload: WorkloadHarness | str,
    candidate_technique: str | list[str] | dict[str, Any],
    baseline_technique: str | list[str] | dict[str, Any] = "baseline",
    *,
    run_id: str = "run-candidate",
    baseline_run_id: str = "run-baseline",
    device: str = "auto",
    batch_size: int | None = None,
    seed: int = 42,
    g3_steps: int = 5,
    measured_speedup: float | None = None,
    tolerances: dict[str, float] | None = None,
    benchmark_ab: dict[str, Any] | None = None,
    aa_noise: dict[str, Any] | None = None,
    min_speedup_pct: float = 5.0,
    max_aa_noise_cv_pct: float = 5.0,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Run deterministic G0-G4 (+ optional G5) validation gates comparing candidate vs baseline."""
    _ = measured_speedup  # Never echo caller-supplied speedup as validated.
    _check_deadline(deadline, "before loading workload")
    harness = load_harness(workload) if isinstance(workload, str) else workload
    eff_device = (
        "cuda"
        if (device == "auto" and torch.cuda.is_available())
        else ("cpu" if device == "auto" else device)
    )
    dev = torch.device(eff_device)
    eff_bs = int(batch_size or harness.default_batch_size)

    gates: list[dict[str, Any]] = []
    cand_name_str = str(candidate_technique)
    tol = {**_default_tolerances(cand_name_str), **(tolerances or {})}

    # --- G0 + G1 + G2 setup: Single deterministic forward & backward pass ---
    g0_pass = False
    base_out_t: torch.Tensor | None = None
    cand_out_t: torch.Tensor | None = None
    base_grads: dict[str, torch.Tensor] = {}
    cand_grads: dict[str, torch.Tensor] = {}

    b_ctx = None
    c_ctx = None
    try:
        _check_deadline(deadline, "before G0")
        b_model, b_opt, b_batch, b_ctx = _build_fresh_pair(harness, baseline_technique, dev, seed, eff_bs)
        try:
            b_res = b_ctx.run_step(lambda: harness.train_step(b_model, b_opt, b_batch, b_ctx))
        finally:
            b_ctx.restore()

        c_model, c_opt, c_batch, c_ctx = _build_fresh_pair(harness, candidate_technique, dev, seed, eff_bs)
        try:
            c_res = c_ctx.run_step(lambda: harness.train_step(c_model, c_opt, c_batch, c_ctx))
        finally:
            c_ctx.restore()

        base_loss_t = b_res["loss"]
        cand_loss_t = c_res["loss"]
        base_out_t = b_res["output"]
        cand_out_t = c_res["output"]

        base_loss_val = float(base_loss_t.detach().item())
        cand_loss_val = float(cand_loss_t.detach().item())
        cand_finite = bool(torch.isfinite(cand_loss_t).all().item()) and bool(
            torch.isfinite(cand_out_t).all().item()
        )
        base_finite = bool(torch.isfinite(base_loss_t).all().item()) and bool(
            torch.isfinite(base_out_t).all().item()
        )
        base_grads = _extract_grad_map(b_model)
        cand_grads = _extract_grad_map(c_model)
        base_grads_finite = all(bool(torch.isfinite(g).all().item()) for g in base_grads.values())
        cand_grads_finite = all(bool(torch.isfinite(g).all().item()) for g in cand_grads.values())
        grads_finite = base_grads_finite and cand_grads_finite

        g0_pass = base_finite and cand_finite and grads_finite
        gates.append(
            {
                "gate": "G0",
                "status": "pass" if g0_pass else "fail",
                "metrics": {
                    "baseline_loss": round(base_loss_val, 6) if math.isfinite(base_loss_val) else None,
                    "candidate_loss": round(cand_loss_val, 6) if math.isfinite(cand_loss_val) else None,
                    "candidate_finite": cand_finite,
                    "grads_finite": grads_finite,
                },
                "message": (
                    "Compile/import/forward/backward completed with finite loss and gradients."
                    if g0_pass
                    else "Non-finite loss, output, or gradients detected in G0."
                ),
            }
        )
    except TimeoutError:
        raise
    except Exception as exc:
        gates.append(
            {
                "gate": "G0",
                "status": "fail",
                "metrics": {"error": str(exc)},
                "message": f"G0 execution failed: {exc}",
            }
        )
        _append_skipped(gates, ("G1", "G2", "G3", "G4", "G5"), "G0")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    if not g0_pass:
        _append_skipped(gates, ("G1", "G2", "G3", "G4", "G5"), "G0")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    # --- G1: Forward Equivalence ---
    assert base_out_t is not None and cand_out_t is not None
    out_finite = bool(torch.isfinite(cand_out_t).all().item())
    cos_sim, rel_l2, max_abs = _cosine_and_l2(base_out_t, cand_out_t)
    g1_pass = (
        out_finite
        and math.isfinite(cos_sim)
        and math.isfinite(rel_l2)
        and cos_sim >= tol["min_forward_cosine"]
        and rel_l2 <= tol["max_forward_rel_l2"]
    )
    gates.append(
        {
            "gate": "G1",
            "status": "pass" if g1_pass else "fail",
            "metrics": {
                "cosine_similarity": round(cos_sim, 8) if math.isfinite(cos_sim) else None,
                "relative_l2_error": round(rel_l2, 8) if math.isfinite(rel_l2) else None,
                "max_abs_diff": round(max_abs, 8) if math.isfinite(max_abs) else None,
                "has_non_finite": not out_finite,
            },
            "message": (
                f"Forward outputs match within tolerance (cos={cos_sim:.6f}, rel_l2={rel_l2:.2e})."
                if g1_pass
                else f"Forward mismatch: cos={cos_sim:.6f}, rel_l2={rel_l2:.2e}."
            ),
        }
    )
    if not g1_pass:
        _append_skipped(gates, ("G2", "G3", "G4", "G5"), "G1")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    # --- G2: Backward / Gradient Equivalence (exact key set match + all finite) ---
    base_keys = set(base_grads.keys())
    cand_keys = set(cand_grads.keys())
    missing_keys = sorted(base_keys - cand_keys)
    extra_keys = sorted(cand_keys - base_keys)

    if not base_keys or missing_keys or extra_keys:
        gates.append(
            {
                "gate": "G2",
                "status": "fail",
                "metrics": {
                    "num_params_compared": len(base_keys & cand_keys),
                    "missing_grad_keys": missing_keys,
                    "extra_grad_keys": extra_keys,
                },
                "message": (
                    "No parameter gradients produced to compare in G2."
                    if not base_keys
                    else f"Gradient key mismatch in G2 (missing={missing_keys}, extra={extra_keys})."
                ),
            }
        )
        _append_skipped(gates, ("G3", "G4", "G5"), "G2")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    ordered_names = sorted(base_keys)
    all_grads_finite = all(
        bool(torch.isfinite(base_grads[n]).all().item())
        and bool(torch.isfinite(cand_grads[n]).all().item())
        for n in ordered_names
    )
    if not all_grads_finite:
        gates.append(
            {
                "gate": "G2",
                "status": "fail",
                "metrics": {"num_params_compared": len(ordered_names), "grads_finite": False},
                "message": "Non-finite parameter gradient detected in G2.",
            }
        )
        _append_skipped(gates, ("G3", "G4", "G5"), "G2")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    per_param_cos: dict[str, float] = {}
    b_flat_list: list[torch.Tensor] = []
    c_flat_list: list[torch.Tensor] = []
    for pname in ordered_names:
        bg = base_grads[pname]
        cg = cand_grads[pname]
        p_cos, _, _ = _cosine_and_l2(bg, cg)
        per_param_cos[pname] = round(p_cos, 6)
        b_flat_list.append(bg.to(dtype=torch.float64).contiguous().reshape(-1))
        c_flat_list.append(cg.to(dtype=torch.float64).contiguous().reshape(-1))

    b_cat = torch.cat(b_flat_list)
    c_cat = torch.cat(c_flat_list)
    g_cos, g_rel_l2, g_max_abs = _cosine_and_l2(b_cat, c_cat)
    b_norm = float(torch.linalg.norm(b_cat).item())
    c_norm = float(torch.linalg.norm(c_cat).item())
    norm_ratio = float(c_norm / (b_norm + 1e-12)) if b_norm > 0 else (1.0 if c_norm == 0 else float("inf"))
    min_param_cos = min(per_param_cos.values())
    g2_pass = (
        math.isfinite(norm_ratio)
        and math.isfinite(g_cos)
        and math.isfinite(g_rel_l2)
        and g_cos >= tol["min_grad_cosine"]
        and g_rel_l2 <= tol["max_grad_rel_l2"]
        and norm_ratio <= tol["max_grad_norm_ratio"]
    )
    gates.append(
        {
            "gate": "G2",
            "status": "pass" if g2_pass else "fail",
            "metrics": {
                "global_grad_cosine": round(g_cos, 8) if math.isfinite(g_cos) else None,
                "min_param_grad_cosine": round(min_param_cos, 8) if math.isfinite(min_param_cos) else None,
                "grad_relative_l2": round(g_rel_l2, 8) if math.isfinite(g_rel_l2) else None,
                "grad_max_abs_diff": round(g_max_abs, 8) if math.isfinite(g_max_abs) else None,
                "grad_norm_ratio": round(norm_ratio, 6) if math.isfinite(norm_ratio) else None,
                "num_params_compared": len(ordered_names),
            },
            "message": (
                f"Backward gradients aligned (cos={g_cos:.6f}, norm_ratio={norm_ratio:.4f})."
                if g2_pass
                else f"Gradient divergence: cos={g_cos:.6f}, rel_l2={g_rel_l2:.2e}, ratio={norm_ratio:.4f}."
            ),
        }
    )
    if not g2_pass:
        _append_skipped(gates, ("G3", "G4", "G5"), "G2")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    # --- G3: Optimizer & Short-Run Stability ---
    eff_steps = max(2, int(g3_steps))
    b_losses: list[float] = []
    c_losses: list[float] = []
    g3_err: str | None = None
    b_model3: torch.nn.Module | None = None
    c_model3: torch.nn.Module | None = None
    b_ctx3 = None
    c_ctx3 = None

    try:
        _check_deadline(deadline, "before G3")
        b_model3, b_opt3, _, b_ctx3 = _build_fresh_pair(harness, baseline_technique, dev, seed, eff_bs)
        for step_idx in range(eff_steps):
            _check_deadline(deadline, f"G3 baseline step {step_idx}")
            step_batch_b = harness.get_fixed_batch(eff_bs, seed=seed + step_idx, device=dev)
            rb = b_ctx3.run_step(lambda: harness.train_step(b_model3, b_opt3, step_batch_b, b_ctx3))
            b_losses.append(float(rb["loss"].detach().item()))
    except TimeoutError:
        raise
    except Exception as exc:
        g3_err = str(exc)
    finally:
        if b_ctx3 is not None:
            b_ctx3.restore()

    if g3_err is None:
        try:
            c_model3, c_opt3, _, c_ctx3 = _build_fresh_pair(harness, candidate_technique, dev, seed, eff_bs)
            for step_idx in range(eff_steps):
                _check_deadline(deadline, f"G3 candidate step {step_idx}")
                step_batch_c = harness.get_fixed_batch(eff_bs, seed=seed + step_idx, device=dev)
                rc = c_ctx3.run_step(lambda: harness.train_step(c_model3, c_opt3, step_batch_c, c_ctx3))
                c_losses.append(float(rc["loss"].detach().item()))
        except TimeoutError:
            raise
        except Exception as exc:
            g3_err = str(exc)
        finally:
            if c_ctx3 is not None:
                c_ctx3.restore()

    all_finite_g3 = (
        g3_err is None
        and len(b_losses) == eff_steps
        and len(c_losses) == eff_steps
        and all(math.isfinite(x) for x in b_losses)
        and all(math.isfinite(x) for x in c_losses)
    )
    if all_finite_g3:
        b_final = b_losses[-1]
        c_final = c_losses[-1]
        loss_drift_pct = abs(c_final - b_final) / (abs(b_final) + 1e-12) * 100.0
        g3_pass = math.isfinite(loss_drift_pct) and loss_drift_pct <= tol["max_loss_drift_pct"]
        gates.append(
            {
                "gate": "G3",
                "status": "pass" if g3_pass else "fail",
                "metrics": {
                    "steps": eff_steps,
                    "baseline_losses": [round(x, 6) for x in b_losses],
                    "candidate_losses": [round(x, 6) for x in c_losses],
                    "final_loss_drift_pct": round(loss_drift_pct, 6),
                },
                "message": (
                    f"Short-run trajectory stable over {eff_steps} steps (drift={loss_drift_pct:.4f}%)."
                    if g3_pass
                    else f"Short-run loss drifted by {loss_drift_pct:.4f}% > {tol['max_loss_drift_pct']}%."
                ),
            }
        )
    else:
        g3_pass = False
        gates.append(
            {
                "gate": "G3",
                "status": "fail",
                "metrics": {
                    "error": g3_err or "non_finite_loss",
                    "candidate_losses": [x if math.isfinite(x) else None for x in c_losses],
                },
                "message": f"G3 short-run stability failed: {g3_err or 'non-finite loss'}.",
            }
        )

    if not g3_pass:
        _append_skipped(gates, ("G4", "G5"), "G3")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    # --- G4: Scientific / Medical Image Quality Metrics ---
    _check_deadline(deadline, "before G4")
    assert b_model3 is not None and c_model3 is not None
    base_sci = harness.evaluate_scientific(b_model3, dev)
    cand_sci = harness.evaluate_scientific(c_model3, dev)

    if not isinstance(base_sci, dict) or not isinstance(cand_sci, dict) or not base_sci or not cand_sci:
        g4_status = "not_evaluated"
        gates.append(
            {
                "gate": "G4",
                "status": "not_evaluated",
                "metrics": {},
                "message": "Workload did not produce scientific metrics; G4 marked not_evaluated.",
            }
        )
    else:
        failures: list[str] = []
        compared_any = False

        if "dsc" in base_sci and "dsc" in cand_sci:
            compared_any = True
            b_dsc, c_dsc = float(base_sci["dsc"]), float(cand_sci["dsc"])
            if not (math.isfinite(b_dsc) and math.isfinite(c_dsc)):
                failures.append("Non-finite DSC metric")
            elif (b_dsc - c_dsc) > tol["max_dsc_drop"]:
                failures.append(f"DSC drop {b_dsc - c_dsc:.4f} > {tol['max_dsc_drop']}")

        if "hd95" in base_sci and "hd95" in cand_sci:
            compared_any = True
            b_hd, c_hd = float(base_sci["hd95"]), float(cand_sci["hd95"])
            hd95_inc = c_hd - b_hd
            if not (math.isfinite(b_hd) and math.isfinite(c_hd) and math.isfinite(hd95_inc)) or hd95_inc > tol["max_hd95_increase"]:
                failures.append(f"HD95 increase {hd95_inc:.4f} > {tol['max_hd95_increase']}")

        if "assd" in base_sci and "assd" in cand_sci:
            compared_any = True
            b_as, c_as = float(base_sci["assd"]), float(cand_sci["assd"])
            assd_inc = c_as - b_as
            if not (math.isfinite(b_as) and math.isfinite(c_as) and math.isfinite(assd_inc)) or assd_inc > tol["max_assd_increase"]:
                failures.append(f"ASSD increase {assd_inc:.4f} > {tol['max_assd_increase']}")

        if "nsd" in base_sci and "nsd" in cand_sci:
            compared_any = True
            b_nsd, c_nsd = float(base_sci["nsd"]), float(cand_sci["nsd"])
            if not (math.isfinite(b_nsd) and math.isfinite(c_nsd)):
                failures.append("Non-finite NSD metric")
            elif (b_nsd - c_nsd) > tol["max_nsd_drop"]:
                failures.append(f"NSD drop {b_nsd - c_nsd:.4f} > {tol['max_nsd_drop']}")

        if not compared_any:
            g4_status = "not_evaluated"
            gates.append(
                {
                    "gate": "G4",
                    "status": "not_evaluated",
                    "metrics": {"baseline": base_sci, "candidate": cand_sci},
                    "message": "No recognized scientific metrics matched between baseline and candidate; G4 marked not_evaluated.",
                }
            )
        else:
            g4_status = "pass" if not failures else "fail"
            gates.append(
                {
                    "gate": "G4",
                    "status": g4_status,
                    "metrics": {"baseline": base_sci, "candidate": cand_sci},
                    "message": (
                        "Scientific/medical image metrics within tolerance."
                        if g4_status == "pass"
                        else "Scientific tolerance violated: " + "; ".join(failures)
                    ),
                }
            )

    if g4_status == "fail":
        _append_skipped(gates, ("G5",), "G4")
        return {
            "run_id": run_id,
            "baseline_run_id": baseline_run_id,
            "gates": gates,
            "overall_status": "rejected",
            "measured_speedup": None,
        }

    # --- G5: Noise-Adjusted Speedup Gate ---
    g5_gate, real_speedup = _evaluate_g5(
        benchmark_ab=benchmark_ab,
        aa_noise=aa_noise,
        min_speedup_pct=min_speedup_pct,
        max_aa_noise_cv_pct=max_aa_noise_cv_pct,
    )
    gates.append(g5_gate)
    g5_status = g5_gate["status"]

    if g5_status == "fail":
        overall_status = "rejected"
        final_speedup = None
    elif g4_status == "pass" and g5_status == "pass":
        overall_status = "accepted"
        final_speedup = real_speedup
    else:
        overall_status = "provisional_candidate"
        final_speedup = real_speedup

    return {
        "run_id": run_id,
        "baseline_run_id": baseline_run_id,
        "gates": gates,
        "overall_status": overall_status,
        "measured_speedup": final_speedup,
    }
