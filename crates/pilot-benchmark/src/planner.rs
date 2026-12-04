//! Benchmark plan freezing, default-deny GPU enforcement, and ROI estimation.

use chrono::Utc;
use pilot_core::{
    BenchmarkPlan, BudgetSpec, EnvironmentKind, PolicyConfig, PolicyEngine, RoiEstimate,
    WorkloadRef,
};
use uuid::Uuid;

/// Estimates return-on-investment for a benchmark budget using [`PolicyEngine::calculate_roi`].
pub fn estimate_plan_roi(budget: &BudgetSpec) -> RoiEstimate {
    let trial_hours = (budget.max_duration_sec.max(0.0)) / 3600.0;
    PolicyEngine::calculate_roi(
        budget.planned_training_hours,
        trial_hours,
        budget.expected_speedup_pct,
    )
}

/// Freezes workload config, enforces default-deny GPU authorization, and computes a [`BenchmarkPlan`].
///
/// `gpu_authorized` remains `false` unless `target_gpu` is non-CPU, `policy.authorize_gpu` is
/// explicitly enabled, `policy.allow_gpu_execution` is true, `policy.force_device != "cpu"`,
/// `policy.name != "cpu-only"`, and remote execution is allowed when targeting `Modal`.
pub fn plan_benchmark(
    workload: WorkloadRef,
    target_gpu: impl Into<String>,
    environment: EnvironmentKind,
    techniques: Vec<String>,
    policy: &PolicyConfig,
    budget: BudgetSpec,
) -> BenchmarkPlan {
    let (plan, _roi) = plan_benchmark_with_roi(
        workload,
        target_gpu,
        environment,
        techniques,
        policy,
        budget,
    );
    plan
}

/// Freezes a [`BenchmarkPlan`] alongside its calculated [`RoiEstimate`].
pub fn plan_benchmark_with_roi(
    workload: WorkloadRef,
    target_gpu: impl Into<String>,
    environment: EnvironmentKind,
    techniques: Vec<String>,
    policy: &PolicyConfig,
    budget: BudgetSpec,
) -> (BenchmarkPlan, RoiEstimate) {
    let roi = estimate_plan_roi(&budget);
    let target_gpu_str = target_gpu.into();
    let is_cpu_target = target_gpu_str.trim().eq_ignore_ascii_case("cpu");

    let (baseline_technique, candidate_techniques) = split_techniques(techniques);
    let aa_noise_repeats = policy
        .default_aa_noise_repeats
        .max(2)
        .min(policy.max_aa_noise_repeats.max(2));

    let mut plan = BenchmarkPlan {
        plan_id: format!("plan-{}", Uuid::new_v4().simple()),
        workload,
        target_gpu: target_gpu_str,
        environment,
        baseline_technique,
        candidate_techniques,
        aa_noise_repeats,
        interleaved: policy.require_interleaved,
        gpu_authorized: false,
        budget,
        created_at: Utc::now().to_rfc3339(),
    };

    if !is_cpu_target && policy.authorize_gpu {
        plan.gpu_authorized = true;
        if !PolicyEngine::check_gpu_authorization(&plan, policy).is_allowed() {
            plan.gpu_authorized = false;
        }
    }

    (plan, roi)
}

fn split_techniques(techniques: Vec<String>) -> (String, Vec<String>) {
    let cleaned: Vec<String> = techniques
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    if let Some(first) = cleaned.first()
        && (first.eq_ignore_ascii_case("baseline") || first.eq_ignore_ascii_case("eager_fp32"))
    {
        return (first.clone(), cleaned[1..].to_vec());
    }

    ("baseline".to_string(), cleaned)
}
