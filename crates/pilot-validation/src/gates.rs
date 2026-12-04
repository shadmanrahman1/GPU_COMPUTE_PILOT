//! Deterministic G0..G5 validation gate evaluator and Python worker validation controller.

use pilot_core::{
    BenchmarkMetrics, BenchmarkPlan, GateId, GateResult, GateStatus, PolicyConfig, PolicyEngine,
    RunStatus, ScientificTolerances, ValidationReport, ValidationVerdict, WorkloadRef,
};
use pilot_runner::{RunnerError, SubprocessRunner, WorkerAction, WorkerRequest};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Duration;
use thiserror::Error;

/// Errors returned by [`ValidationController`].
#[derive(Debug, Error)]
pub enum ValidationError {
    #[error(transparent)]
    Runner(#[from] RunnerError),

    #[error("failed to parse validation payload: {0}")]
    Parse(String),
}

/// Deterministic numerical thresholds for gates G0..G4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NumericGateThresholds {
    pub min_forward_cosine: f64,
    pub max_forward_rel_l2: f64,
    pub min_grad_cosine: f64,
    pub max_grad_rel_l2: f64,
    pub max_grad_norm_ratio: f64,
    pub max_loss_drift_pct: f64,
    pub max_dsc_drop: f64,
    pub max_hd95_increase: f64,
    pub max_assd_increase: f64,
    pub max_nsd_drop: f64,
}

impl NumericGateThresholds {
    /// Derives deterministic tolerances from `technique` and workload [`ScientificTolerances`].
    pub fn for_technique(technique: &str, tolerances: &ScientificTolerances) -> Self {
        let lower = technique.to_ascii_lowercase();
        let is_reduced = lower.contains("fp16") || lower.contains("bf16") || lower.contains("tf32");

        let mut cfg = Self {
            min_forward_cosine: if is_reduced { 0.995 } else { 0.9999 },
            max_forward_rel_l2: if is_reduced { 0.05 } else { 1e-3 },
            min_grad_cosine: if is_reduced { 0.99 } else { 0.9995 },
            max_grad_rel_l2: if is_reduced { 0.1 } else { 2e-3 },
            max_grad_norm_ratio: 5.0,
            max_loss_drift_pct: tolerances.max_loss_drift_pct.unwrap_or(if is_reduced {
                5.0
            } else {
                0.5
            }),
            max_dsc_drop: tolerances.max_dsc_drop.unwrap_or(0.01),
            max_hd95_increase: tolerances.max_hd95_increase.unwrap_or(1.0),
            max_assd_increase: extra_tol(tolerances, "max_assd_increase").unwrap_or(0.5),
            max_nsd_drop: extra_tol(tolerances, "max_nsd_drop").unwrap_or(0.02),
        };

        if let Some(v) = extra_tol(tolerances, "min_forward_cosine") {
            cfg.min_forward_cosine = v;
        }
        if let Some(v) = extra_tol(tolerances, "max_forward_rel_l2") {
            cfg.max_forward_rel_l2 = v;
        }
        if let Some(v) = extra_tol(tolerances, "min_grad_cosine") {
            cfg.min_grad_cosine = v;
        }
        if let Some(v) = extra_tol(tolerances, "max_grad_rel_l2") {
            cfg.max_grad_rel_l2 = v;
        }
        if let Some(v) = extra_tol(tolerances, "max_grad_norm_ratio") {
            cfg.max_grad_norm_ratio = v;
        }

        cfg
    }

    fn to_worker_json(&self) -> serde_json::Value {
        serde_json::json!({
            "min_forward_cosine": self.min_forward_cosine,
            "max_forward_rel_l2": self.max_forward_rel_l2,
            "min_grad_cosine": self.min_grad_cosine,
            "max_grad_rel_l2": self.max_grad_rel_l2,
            "max_grad_norm_ratio": self.max_grad_norm_ratio,
            "max_loss_drift_pct": self.max_loss_drift_pct,
            "max_dsc_drop": self.max_dsc_drop,
            "max_hd95_increase": self.max_hd95_increase,
            "max_assd_increase": self.max_assd_increase,
            "max_nsd_drop": self.max_nsd_drop,
        })
    }
}

fn extra_tol(tolerances: &ScientificTolerances, key: &str) -> Option<f64> {
    tolerances.extra.get(key).and_then(|v| *v)
}

/// Direct structured metrics input for pure-Rust deterministic G0..G5 evaluation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ValidationMetricsInput {
    pub baseline_loss: Option<f64>,
    pub candidate_loss: Option<f64>,
    pub candidate_finite: bool,
    pub grads_finite: bool,
    pub forward_cosine: Option<f64>,
    pub forward_rel_l2: Option<f64>,
    pub forward_has_non_finite: bool,
    pub grad_cosine: Option<f64>,
    pub grad_rel_l2: Option<f64>,
    pub grad_norm_ratio: Option<f64>,
    pub num_params_compared: usize,
    pub loss_drift_pct: Option<f64>,
    pub trajectory_all_finite: bool,
    #[serde(default)]
    pub baseline_scientific: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    pub candidate_scientific: Option<BTreeMap<String, f64>>,
}

/// Controller executing Python worker G0..G4 checks and deterministic G0..G5 gate verdicts.
#[derive(Clone)]
pub struct ValidationController {
    runner: SubprocessRunner,
    policy: PolicyConfig,
}

impl ValidationController {
    /// Creates a new [`ValidationController`].
    pub fn new(runner: SubprocessRunner, policy: PolicyConfig) -> Self {
        Self { runner, policy }
    }

    /// Returns the underlying [`SubprocessRunner`].
    pub fn runner(&self) -> &SubprocessRunner {
        &self.runner
    }

    /// Returns the active [`PolicyConfig`].
    pub fn policy(&self) -> &PolicyConfig {
        &self.policy
    }

    /// Calls `SubprocessRunner` with `action: "validate"` and deterministically evaluates G0..G5.
    #[allow(clippy::too_many_arguments)]
    pub async fn validate_plan(
        &self,
        plan: &BenchmarkPlan,
        candidate_technique: &str,
        run_id: &str,
        baseline_run_id: &str,
        g3_steps: Option<u64>,
        baseline_metrics: Option<&BenchmarkMetrics>,
        candidate_metrics: Option<&BenchmarkMetrics>,
        aa_noise_cv_pct: Option<f64>,
    ) -> Result<ValidationReport, ValidationError> {
        let (workload, batch_size, seed, tolerances) = match &plan.workload {
            WorkloadRef::Id(id) => (id.clone(), None, 42, ScientificTolerances::default()),
            WorkloadRef::Spec(spec) => (
                spec.entry_module.clone().unwrap_or_else(|| spec.id.clone()),
                Some(spec.batch_size),
                spec.seed,
                spec.scientific_tolerances.clone(),
            ),
        };

        let device = if plan.target_gpu.eq_ignore_ascii_case("cpu")
            || self.policy.force_device.eq_ignore_ascii_case("cpu")
        {
            "cpu".to_string()
        } else if plan.gpu_authorized {
            "cuda".to_string()
        } else {
            "auto".to_string()
        };

        let thresholds = NumericGateThresholds::for_technique(candidate_technique, &tolerances);
        let measured_speedup = match (baseline_metrics, candidate_metrics) {
            (Some(b), Some(c))
                if b.step_latency_median_ms > 0.0 && c.step_latency_median_ms > 0.0 =>
            {
                Some(b.step_latency_median_ms / c.step_latency_median_ms)
            }
            _ => None,
        };

        let req = WorkerRequest::new(
            WorkerAction::Validate,
            serde_json::json!({
                "workload": workload,
                "candidate_technique": candidate_technique,
                "baseline_technique": plan.baseline_technique,
                "run_id": run_id,
                "baseline_run_id": baseline_run_id,
                "device": device,
                "batch_size": batch_size,
                "seed": seed,
                "g3_steps": g3_steps.unwrap_or(5),
                "measured_speedup": measured_speedup,
                "tolerances": thresholds.to_worker_json(),
            }),
        );

        let timeout =
            if plan.budget.max_duration_sec.is_finite() && plan.budget.max_duration_sec > 0.0 {
                Some(Duration::from_secs_f64(plan.budget.max_duration_sec))
            } else {
                None
            };

        let val = self
            .runner
            .execute(req, Some(plan), &self.policy, timeout, Some(run_id))
            .await?;

        let worker_report: ValidationReport = serde_json::from_value(val)
            .map_err(|e| ValidationError::Parse(PolicyEngine::redact_secrets(&e.to_string())))?;

        Ok(evaluate_from_worker_report(
            &worker_report,
            candidate_technique,
            &tolerances,
            &self.policy,
            baseline_metrics,
            candidate_metrics,
            aa_noise_cv_pct,
        ))
    }
}

/// Deterministically re-evaluates a worker [`ValidationReport`] (G0..G4) plus G5 against
/// `PolicyConfig` and `ScientificTolerances`.
pub fn evaluate_from_worker_report(
    worker_report: &ValidationReport,
    candidate_technique: &str,
    tolerances: &ScientificTolerances,
    policy: &PolicyConfig,
    baseline_metrics: Option<&BenchmarkMetrics>,
    candidate_metrics: Option<&BenchmarkMetrics>,
    aa_noise_cv_pct: Option<f64>,
) -> ValidationReport {
    let thresholds = NumericGateThresholds::for_technique(candidate_technique, tolerances);
    let mut gates = Vec::with_capacity(6);

    let g0 = evaluate_g0_from_gate(find_gate(worker_report, GateId::G0));
    let g0_passed = g0.status == GateStatus::Pass;
    gates.push(g0);

    let g1 = if g0_passed {
        evaluate_g1_from_gate(find_gate(worker_report, GateId::G1), &thresholds)
    } else {
        not_evaluated_after_g0(GateId::G1)
    };
    gates.push(g1);

    let g2 = if g0_passed {
        evaluate_g2_from_gate(find_gate(worker_report, GateId::G2), &thresholds)
    } else {
        not_evaluated_after_g0(GateId::G2)
    };
    gates.push(g2);

    let g3 = if g0_passed {
        evaluate_g3_from_gate(find_gate(worker_report, GateId::G3), &thresholds)
    } else {
        not_evaluated_after_g0(GateId::G3)
    };
    gates.push(g3);

    let g4 = if g0_passed {
        evaluate_g4_from_gate(find_gate(worker_report, GateId::G4), &thresholds)
    } else {
        not_evaluated_after_g0(GateId::G4)
    };
    gates.push(g4);

    let (g5, speedup_ratio) =
        evaluate_g5(baseline_metrics, candidate_metrics, aa_noise_cv_pct, policy);
    gates.push(g5);

    finalize_report(
        worker_report.run_id.clone(),
        worker_report.baseline_run_id.clone(),
        gates,
        speedup_ratio,
    )
}

/// Deterministically evaluates G0..G5 directly from structured Rust [`ValidationMetricsInput`] and
/// optional benchmark telemetry.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_from_metrics(
    run_id: impl Into<String>,
    baseline_run_id: impl Into<String>,
    candidate_technique: &str,
    input: &ValidationMetricsInput,
    tolerances: &ScientificTolerances,
    policy: &PolicyConfig,
    baseline_metrics: Option<&BenchmarkMetrics>,
    candidate_metrics: Option<&BenchmarkMetrics>,
    aa_noise_cv_pct: Option<f64>,
) -> ValidationReport {
    let thresholds = NumericGateThresholds::for_technique(candidate_technique, tolerances);
    let mut gates = Vec::with_capacity(6);

    // G0
    let g0_pass = input.candidate_finite
        && input.grads_finite
        && input.baseline_loss.is_some_and(f64::is_finite)
        && input.candidate_loss.is_some_and(f64::is_finite);
    let mut g0_metrics = BTreeMap::new();
    if let Some(v) = input.baseline_loss {
        g0_metrics.insert("baseline_loss".to_string(), serde_json::json!(v));
    }
    if let Some(v) = input.candidate_loss {
        g0_metrics.insert("candidate_loss".to_string(), serde_json::json!(v));
    }
    g0_metrics.insert(
        "candidate_finite".to_string(),
        serde_json::json!(input.candidate_finite),
    );
    g0_metrics.insert(
        "grads_finite".to_string(),
        serde_json::json!(input.grads_finite),
    );
    gates.push(GateResult {
        gate: GateId::G0,
        status: if g0_pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g0_metrics,
        message: if g0_pass {
            "Compile/functional execution completed with finite loss and gradients.".to_string()
        } else {
            "G0 failed: non-finite loss or gradients.".to_string()
        },
    });

    if !g0_pass {
        for g in [GateId::G1, GateId::G2, GateId::G3, GateId::G4] {
            gates.push(not_evaluated_after_g0(g));
        }
        let (g5, speedup_ratio) =
            evaluate_g5(baseline_metrics, candidate_metrics, aa_noise_cv_pct, policy);
        gates.push(g5);
        return finalize_report(run_id.into(), baseline_run_id.into(), gates, speedup_ratio);
    }

    // G1
    let mut g1_metrics = BTreeMap::new();
    let g1_pass = match (input.forward_cosine, input.forward_rel_l2) {
        (Some(cos), Some(l2)) => {
            g1_metrics.insert("cosine_similarity".to_string(), serde_json::json!(cos));
            g1_metrics.insert("relative_l2_error".to_string(), serde_json::json!(l2));
            g1_metrics.insert(
                "has_non_finite".to_string(),
                serde_json::json!(input.forward_has_non_finite),
            );
            !input.forward_has_non_finite
                && cos.is_finite()
                && l2.is_finite()
                && cos >= thresholds.min_forward_cosine
                && l2 <= thresholds.max_forward_rel_l2
        }
        _ => false,
    };
    gates.push(GateResult {
        gate: GateId::G1,
        status: if g1_pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g1_metrics,
        message: if g1_pass {
            "Forward output equivalence within tolerance.".to_string()
        } else {
            "G1 forward equivalence check failed.".to_string()
        },
    });

    // G2
    let mut g2_metrics = BTreeMap::new();
    let g2_pass = match (input.grad_cosine, input.grad_rel_l2, input.grad_norm_ratio) {
        (Some(cos), Some(l2), Some(ratio)) if input.num_params_compared > 0 => {
            g2_metrics.insert("global_grad_cosine".to_string(), serde_json::json!(cos));
            g2_metrics.insert("grad_relative_l2".to_string(), serde_json::json!(l2));
            g2_metrics.insert("grad_norm_ratio".to_string(), serde_json::json!(ratio));
            g2_metrics.insert(
                "num_params_compared".to_string(),
                serde_json::json!(input.num_params_compared),
            );
            cos.is_finite()
                && l2.is_finite()
                && ratio.is_finite()
                && cos >= thresholds.min_grad_cosine
                && l2 <= thresholds.max_grad_rel_l2
                && ratio <= thresholds.max_grad_norm_ratio
        }
        _ => false,
    };
    gates.push(GateResult {
        gate: GateId::G2,
        status: if g2_pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g2_metrics,
        message: if g2_pass {
            "Backward gradient equivalence within tolerance.".to_string()
        } else {
            "G2 backward gradient check failed.".to_string()
        },
    });

    // G3
    let mut g3_metrics = BTreeMap::new();
    let g3_pass = match input.loss_drift_pct {
        Some(drift) => {
            g3_metrics.insert("final_loss_drift_pct".to_string(), serde_json::json!(drift));
            input.trajectory_all_finite
                && drift.is_finite()
                && drift <= thresholds.max_loss_drift_pct
        }
        None => false,
    };
    gates.push(GateResult {
        gate: GateId::G3,
        status: if g3_pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g3_metrics,
        message: if g3_pass {
            "Short-horizon optimizer loss trajectory within tolerance.".to_string()
        } else {
            "G3 short-horizon trajectory drift exceeded tolerance or failed.".to_string()
        },
    });

    // G4
    let g4 = evaluate_g4_maps(
        input.baseline_scientific.as_ref(),
        input.candidate_scientific.as_ref(),
        &thresholds,
    );
    gates.push(g4);

    // G5
    let (g5, speedup_ratio) =
        evaluate_g5(baseline_metrics, candidate_metrics, aa_noise_cv_pct, policy);
    gates.push(g5);

    finalize_report(run_id.into(), baseline_run_id.into(), gates, speedup_ratio)
}

fn find_gate(report: &ValidationReport, id: GateId) -> Option<&GateResult> {
    report.gates.iter().find(|g| g.gate == id)
}

fn not_evaluated_after_g0(gate: GateId) -> GateResult {
    GateResult {
        gate,
        status: GateStatus::NotEvaluated,
        metrics: BTreeMap::new(),
        message: "Not evaluated because G0 failed.".to_string(),
    }
}

fn evaluate_g0_from_gate(gate: Option<&GateResult>) -> GateResult {
    let Some(g) = gate else {
        return GateResult {
            gate: GateId::G0,
            status: GateStatus::Fail,
            metrics: BTreeMap::new(),
            message: "G0 gate missing from worker output.".to_string(),
        };
    };

    let cand_finite = metric_bool(&g.metrics, "candidate_finite").unwrap_or(false);
    let grads_finite = metric_bool(&g.metrics, "grads_finite").unwrap_or(false);
    let base_loss_ok = metric_f64(&g.metrics, "baseline_loss").is_some_and(f64::is_finite);
    let cand_loss_ok = metric_f64(&g.metrics, "candidate_loss").is_some_and(f64::is_finite);

    let pass =
        g.status == GateStatus::Pass && cand_finite && grads_finite && base_loss_ok && cand_loss_ok;

    GateResult {
        gate: GateId::G0,
        status: if pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g.metrics.clone(),
        message: PolicyEngine::redact_secrets(&g.message),
    }
}

fn evaluate_g1_from_gate(gate: Option<&GateResult>, tol: &NumericGateThresholds) -> GateResult {
    let Some(g) = gate else {
        return GateResult {
            gate: GateId::G1,
            status: GateStatus::Fail,
            metrics: BTreeMap::new(),
            message: "G1 gate missing from worker output.".to_string(),
        };
    };

    let has_non_finite = metric_bool(&g.metrics, "has_non_finite").unwrap_or(true);
    let cos = metric_f64(&g.metrics, "cosine_similarity");
    let rel_l2 = metric_f64(&g.metrics, "relative_l2_error");

    let pass = match (cos, rel_l2) {
        (Some(c), Some(l2)) => {
            !has_non_finite
                && c.is_finite()
                && l2.is_finite()
                && c >= tol.min_forward_cosine
                && l2 <= tol.max_forward_rel_l2
        }
        _ => false,
    };

    GateResult {
        gate: GateId::G1,
        status: if pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g.metrics.clone(),
        message: if pass {
            format!(
                "Forward equivalence passed (cos >= {:.4}, rel_l2 <= {:.2e}).",
                tol.min_forward_cosine, tol.max_forward_rel_l2
            )
        } else {
            format!(
                "G1 failed (thresholds: cos >= {:.4}, rel_l2 <= {:.2e}): {}",
                tol.min_forward_cosine,
                tol.max_forward_rel_l2,
                PolicyEngine::redact_secrets(&g.message)
            )
        },
    }
}

fn evaluate_g2_from_gate(gate: Option<&GateResult>, tol: &NumericGateThresholds) -> GateResult {
    let Some(g) = gate else {
        return GateResult {
            gate: GateId::G2,
            status: GateStatus::Fail,
            metrics: BTreeMap::new(),
            message: "G2 gate missing from worker output.".to_string(),
        };
    };

    let num_params = g
        .metrics
        .get("num_params_compared")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cos = metric_f64(&g.metrics, "global_grad_cosine");
    let rel_l2 = metric_f64(&g.metrics, "grad_relative_l2");
    let ratio = metric_f64(&g.metrics, "grad_norm_ratio");

    let pass = match (cos, rel_l2, ratio) {
        (Some(c), Some(l2), Some(r)) if num_params > 0 => {
            c.is_finite()
                && l2.is_finite()
                && r.is_finite()
                && c >= tol.min_grad_cosine
                && l2 <= tol.max_grad_rel_l2
                && r <= tol.max_grad_norm_ratio
        }
        _ => false,
    };

    GateResult {
        gate: GateId::G2,
        status: if pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g.metrics.clone(),
        message: if pass {
            format!(
                "Backward gradient equivalence passed (cos >= {:.4}, rel_l2 <= {:.2e}, norm_ratio <= {:.2}).",
                tol.min_grad_cosine, tol.max_grad_rel_l2, tol.max_grad_norm_ratio
            )
        } else {
            format!("G2 failed: {}", PolicyEngine::redact_secrets(&g.message))
        },
    }
}

fn evaluate_g3_from_gate(gate: Option<&GateResult>, tol: &NumericGateThresholds) -> GateResult {
    let Some(g) = gate else {
        return GateResult {
            gate: GateId::G3,
            status: GateStatus::Fail,
            metrics: BTreeMap::new(),
            message: "G3 gate missing from worker output.".to_string(),
        };
    };

    let drift = metric_f64(&g.metrics, "final_loss_drift_pct");
    let losses_finite = check_loss_array_finite(g.metrics.get("baseline_losses"))
        && check_loss_array_finite(g.metrics.get("candidate_losses"));

    let pass = match drift {
        Some(d) => losses_finite && d.is_finite() && d <= tol.max_loss_drift_pct,
        None => false,
    };

    GateResult {
        gate: GateId::G3,
        status: if pass {
            GateStatus::Pass
        } else {
            GateStatus::Fail
        },
        metrics: g.metrics.clone(),
        message: if pass {
            format!(
                "Short-horizon optimizer trajectory passed (drift <= {:.3}%).",
                tol.max_loss_drift_pct
            )
        } else {
            format!(
                "G3 failed (max_loss_drift_pct={:.3}%): {}",
                tol.max_loss_drift_pct,
                PolicyEngine::redact_secrets(&g.message)
            )
        },
    }
}

fn check_loss_array_finite(val: Option<&serde_json::Value>) -> bool {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return true;
    };
    !arr.is_empty()
        && arr
            .iter()
            .all(|item| item.as_f64().is_some_and(f64::is_finite))
}

fn evaluate_g4_from_gate(gate: Option<&GateResult>, tol: &NumericGateThresholds) -> GateResult {
    let Some(g) = gate else {
        return GateResult {
            gate: GateId::G4,
            status: GateStatus::NotEvaluated,
            metrics: BTreeMap::new(),
            message: "Scientific metrics not supplied; G4 not evaluated (cannot claim full scientific preservation).".to_string(),
        };
    };

    let base_map = extract_sci_map(g.metrics.get("baseline"));
    let cand_map = extract_sci_map(g.metrics.get("candidate"));
    evaluate_g4_maps(base_map.as_ref(), cand_map.as_ref(), tol)
}

fn extract_sci_map(val: Option<&serde_json::Value>) -> Option<BTreeMap<String, f64>> {
    let obj = val?.as_object()?;
    let mut map = BTreeMap::new();
    for (k, v) in obj {
        if let Some(num) = v.as_f64() {
            map.insert(k.to_ascii_lowercase(), num);
        }
    }
    if map.is_empty() { None } else { Some(map) }
}

fn evaluate_g4_maps(
    baseline: Option<&BTreeMap<String, f64>>,
    candidate: Option<&BTreeMap<String, f64>>,
    tol: &NumericGateThresholds,
) -> GateResult {
    let (Some(base), Some(cand)) = (baseline, candidate) else {
        return GateResult {
            gate: GateId::G4,
            status: GateStatus::NotEvaluated,
            metrics: BTreeMap::new(),
            message: "Scientific metrics not supplied; G4 not evaluated (cannot claim full scientific preservation).".to_string(),
        };
    };

    let base_norm: BTreeMap<String, f64> = base
        .iter()
        .map(|(k, v)| (k.to_ascii_lowercase(), *v))
        .collect();
    let cand_norm: BTreeMap<String, f64> = cand
        .iter()
        .map(|(k, v)| (k.to_ascii_lowercase(), *v))
        .collect();

    let mut checked = 0usize;
    let mut failures = Vec::new();

    if let (Some(&b_dsc), Some(&c_dsc)) = (base_norm.get("dsc"), cand_norm.get("dsc")) {
        checked += 1;
        let drop = b_dsc - c_dsc;
        if !drop.is_finite() || drop > tol.max_dsc_drop {
            failures.push(format!("DSC drop {drop:.4} > {:.4}", tol.max_dsc_drop));
        }
    }

    if let (Some(&b_hd), Some(&c_hd)) = (base_norm.get("hd95"), cand_norm.get("hd95")) {
        checked += 1;
        let inc = c_hd - b_hd;
        if !inc.is_finite() || inc > tol.max_hd95_increase {
            failures.push(format!(
                "HD95 increase {inc:.4} > {:.4}",
                tol.max_hd95_increase
            ));
        }
    }

    if let (Some(&b_assd), Some(&c_assd)) = (base_norm.get("assd"), cand_norm.get("assd")) {
        checked += 1;
        let inc = c_assd - b_assd;
        if !inc.is_finite() || inc > tol.max_assd_increase {
            failures.push(format!(
                "ASSD increase {inc:.4} > {:.4}",
                tol.max_assd_increase
            ));
        }
    }

    if let (Some(&b_nsd), Some(&c_nsd)) = (base_norm.get("nsd"), cand_norm.get("nsd")) {
        checked += 1;
        let drop = b_nsd - c_nsd;
        if !drop.is_finite() || drop > tol.max_nsd_drop {
            failures.push(format!("NSD drop {drop:.4} > {:.4}", tol.max_nsd_drop));
        }
    }

    if checked == 0 {
        return GateResult {
            gate: GateId::G4,
            status: GateStatus::NotEvaluated,
            metrics: BTreeMap::new(),
            message:
                "No comparable DSC/HD95/ASSD/NSD scientific metrics supplied; G4 not evaluated."
                    .to_string(),
        };
    }

    let mut metrics = BTreeMap::new();
    metrics.insert("baseline".to_string(), serde_json::json!(base_norm));
    metrics.insert("candidate".to_string(), serde_json::json!(cand_norm));

    if failures.is_empty() {
        GateResult {
            gate: GateId::G4,
            status: GateStatus::Pass,
            metrics,
            message: "Scientific/medical quality gate passed within tolerances.".to_string(),
        }
    } else {
        GateResult {
            gate: GateId::G4,
            status: GateStatus::Fail,
            metrics,
            message: format!("G4 scientific tolerance violated: {}", failures.join("; ")),
        }
    }
}

/// Evaluates G5 speedup acceptance against A/A noise CV, policy margin, and thermal drift.
pub fn evaluate_g5(
    baseline: Option<&BenchmarkMetrics>,
    candidate: Option<&BenchmarkMetrics>,
    aa_noise_cv_pct: Option<f64>,
    policy: &PolicyConfig,
) -> (GateResult, Option<f64>) {
    let (Some(b), Some(c)) = (baseline, candidate) else {
        return (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::NotEvaluated,
                metrics: BTreeMap::new(),
                message: "Benchmark metrics not supplied; G5 speedup acceptance not evaluated."
                    .to_string(),
            },
            None,
        );
    };

    let mut metrics = BTreeMap::new();
    metrics.insert(
        "baseline_status".to_string(),
        serde_json::json!(format!("{:?}", b.status)),
    );
    metrics.insert(
        "candidate_status".to_string(),
        serde_json::json!(format!("{:?}", c.status)),
    );

    if b.status == RunStatus::InvalidThermalDrift || c.status == RunStatus::InvalidThermalDrift {
        return (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::Fail,
                metrics,
                message: "G5 failed: run invalidated by thermal/clock drift.".to_string(),
            },
            None,
        );
    }

    if b.status != RunStatus::Completed || c.status != RunStatus::Completed {
        return (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::Fail,
                metrics,
                message: "G5 failed: baseline or candidate run did not complete cleanly."
                    .to_string(),
            },
            None,
        );
    }

    if b.step_latency_median_ms <= 0.0
        || c.step_latency_median_ms <= 0.0
        || !b.step_latency_median_ms.is_finite()
        || !c.step_latency_median_ms.is_finite()
    {
        return (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::Fail,
                metrics,
                message: "G5 failed: invalid non-positive or non-finite median latency."
                    .to_string(),
            },
            None,
        );
    }

    let speedup_ratio = b.step_latency_median_ms / c.step_latency_median_ms;
    let speedup_pct = (speedup_ratio - 1.0) * 100.0;
    metrics.insert(
        "speedup_ratio".to_string(),
        serde_json::json!(speedup_ratio),
    );
    metrics.insert("speedup_pct".to_string(), serde_json::json!(speedup_pct));

    let effective_cv = aa_noise_cv_pct.or(c.aa_noise_cv_pct).or(b.aa_noise_cv_pct);

    let Some(cv_pct) = effective_cv else {
        return (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::NotEvaluated,
                metrics,
                message: "G5 not evaluated: A/A noise CV (%) unavailable; cannot verify speedup over noise floor."
                    .to_string(),
            },
            Some(speedup_ratio),
        );
    };

    let required_pct = cv_pct + policy.min_speedup_over_noise_pct;
    metrics.insert("aa_noise_cv_pct".to_string(), serde_json::json!(cv_pct));
    metrics.insert(
        "required_speedup_pct".to_string(),
        serde_json::json!(required_pct),
    );

    if speedup_pct > required_pct {
        (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::Pass,
                metrics,
                message: format!(
                    "G5 speedup accepted: {speedup_pct:.2}% ({speedup_ratio:.3}x) > {required_pct:.2}% (CV {cv_pct:.2}% + margin {:.2}%).",
                    policy.min_speedup_over_noise_pct
                ),
            },
            Some(speedup_ratio),
        )
    } else {
        (
            GateResult {
                gate: GateId::G5,
                status: GateStatus::Fail,
                metrics,
                message: format!(
                    "G5 failed: speedup {speedup_pct:.2}% ({speedup_ratio:.3}x) does not strictly exceed {required_pct:.2}% (CV {cv_pct:.2}% + margin {:.2}%).",
                    policy.min_speedup_over_noise_pct
                ),
            },
            Some(speedup_ratio),
        )
    }
}

fn finalize_report(
    run_id: String,
    baseline_run_id: String,
    gates: Vec<GateResult>,
    speedup_ratio: Option<f64>,
) -> ValidationReport {
    let status_of = |id: GateId| -> GateStatus {
        gates
            .iter()
            .find(|g| g.gate == id)
            .map(|g| g.status)
            .unwrap_or(GateStatus::NotEvaluated)
    };

    let g0_to_g4_any_fail = [GateId::G0, GateId::G1, GateId::G2, GateId::G3, GateId::G4]
        .into_iter()
        .any(|id| status_of(id) == GateStatus::Fail);
    let g5_status = status_of(GateId::G5);

    let g0_to_g3_all_pass = [GateId::G0, GateId::G1, GateId::G2, GateId::G3]
        .into_iter()
        .all(|id| status_of(id) == GateStatus::Pass);
    let g4_status = status_of(GateId::G4);

    let overall_status = if g0_to_g4_any_fail || g5_status == GateStatus::Fail {
        ValidationVerdict::Rejected
    } else if g0_to_g3_all_pass && g4_status == GateStatus::Pass && g5_status == GateStatus::Pass {
        ValidationVerdict::Accepted
    } else if g0_to_g3_all_pass
        && matches!(
            g4_status,
            GateStatus::Pass | GateStatus::NotEvaluated | GateStatus::Skipped
        )
        && matches!(
            g5_status,
            GateStatus::Pass | GateStatus::NotEvaluated | GateStatus::Skipped
        )
    {
        ValidationVerdict::ProvisionalCandidate
    } else {
        ValidationVerdict::Rejected
    };

    let measured_speedup = if overall_status == ValidationVerdict::Rejected {
        None
    } else {
        speedup_ratio
    };

    ValidationReport {
        run_id,
        baseline_run_id,
        gates,
        overall_status,
        measured_speedup,
    }
}

fn metric_f64(map: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<f64> {
    map.get(key).and_then(|v| v.as_f64())
}

fn metric_bool(map: &BTreeMap<String, serde_json::Value>, key: &str) -> Option<bool> {
    map.get(key).and_then(|v| v.as_bool())
}
