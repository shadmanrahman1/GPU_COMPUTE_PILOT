//! Benchmark orchestration controller dispatching runs, checking thermal drift, and persisting provenance.

use chrono::Utc;
use pilot_core::{
    BenchmarkMetrics, BenchmarkPlan, BenchmarkRole, GpuTelemetry, PolicyConfig, PolicyEngine,
    ProfilerSummary, RunStatus, WorkloadRef,
};
use pilot_hardware::detect_environment;
use pilot_knowledge::{KnowledgeError, KnowledgeStore};
use pilot_runner::{RunnerError, SubprocessRunner, WorkerAction, WorkerRequest};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;
use tracing::warn;
use uuid::Uuid;

/// Errors produced by [`BenchmarkController`].
#[derive(Debug, Error)]
pub enum BenchmarkError {
    #[error(transparent)]
    Runner(#[from] RunnerError),

    #[error(transparent)]
    Knowledge(#[from] KnowledgeError),

    #[error("failed to parse worker response payload: {0}")]
    Parse(String),

    #[error("invalid benchmark plan: {0}")]
    InvalidPlan(String),
}

/// Output of `run_aa_noise` matching `run_aa_noise_control` in `benchmark.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AaNoiseResult {
    pub plan_id: String,
    pub repeats: u32,
    pub aa_noise_cv_pct: f64,
    pub relative_drift_pct: f64,
    pub median_latencies_ms: Vec<f64>,
    pub runs: Vec<BenchmarkMetrics>,
}

/// Output of `run_interleaved_ab` matching `run_interleaved_ab` in `benchmark.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterleavedAbResult {
    pub plan_id: String,
    pub interleaved: bool,
    pub rounds: u32,
    pub sequence: Vec<String>,
    pub baseline_median_ms: f64,
    pub candidate_median_ms: f64,
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
    #[serde(default)]
    pub measured_speedup: Option<f64>,
    pub baseline_runs: Vec<BenchmarkMetrics>,
    pub candidate_runs: Vec<BenchmarkMetrics>,
    pub runs: Vec<BenchmarkMetrics>,
}

/// Checks SM clock drop and GPU temperature against `policy`, marking `RunStatus::InvalidThermalDrift`.
pub fn check_thermal_drift(
    metrics: &mut BenchmarkMetrics,
    policy: &PolicyConfig,
) -> Option<String> {
    let tel = &metrics.gpu_telemetry;

    if let (Some(start), Some(end)) = (tel.clock_sm_mhz_start, tel.clock_sm_mhz_end)
        && start > 0.0
    {
        let drop_pct = ((start - end) / start) * 100.0;
        if drop_pct > policy.max_clock_drop_pct {
            if policy.invalidate_on_thermal_drift {
                metrics.status = RunStatus::InvalidThermalDrift;
                metrics.aa_noise_cv_pct = None;
            }
            return Some(format!(
                "SM clock drop {drop_pct:.2}% exceeded policy limit {:.2}% ({start} -> {end} MHz)",
                policy.max_clock_drop_pct
            ));
        }
    }

    if let Some(temp_c) = tel.temperature_c
        && temp_c > policy.max_temp_c
    {
        if policy.invalidate_on_thermal_drift {
            metrics.status = RunStatus::InvalidThermalDrift;
            metrics.aa_noise_cv_pct = None;
        }
        return Some(format!(
            "GPU temperature {temp_c:.1}C exceeded policy limit {:.1}C",
            policy.max_temp_c
        ));
    }

    None
}

/// Resolves the current git HEAD commit SHA in `repo_root`, returning `"unknown"` if unavailable.
pub fn detect_git_commit(repo_root: &Path) -> String {
    let output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_root)
        .output();
    match output {
        Ok(out) if out.status.success() => {
            let sha = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if sha.is_empty() {
                "unknown".to_string()
            } else {
                sha
            }
        }
        _ => "unknown".to_string(),
    }
}

/// Orchestrates baseline, A/A noise, candidate, profiling, and interleaved A/B benchmark runs.
#[derive(Clone)]
pub struct BenchmarkController {
    runner: SubprocessRunner,
    store: Arc<Mutex<KnowledgeStore>>,
    policy: PolicyConfig,
    environment_fingerprint: String,
    source_commit: String,
}

impl BenchmarkController {
    /// Creates a controller, probing the live environment fingerprint and git HEAD SHA.
    pub fn new(runner: SubprocessRunner, store: KnowledgeStore, policy: PolicyConfig) -> Self {
        let env_snap = detect_environment(None);
        let commit = detect_git_commit(runner.discovery().repo_root());
        Self {
            runner,
            store: Arc::new(Mutex::new(store)),
            policy,
            environment_fingerprint: env_snap.environment_fingerprint,
            source_commit: commit,
        }
    }

    /// Creates a controller with explicit provenance strings (useful in deterministic tests).
    pub fn with_provenance(
        runner: SubprocessRunner,
        store: KnowledgeStore,
        policy: PolicyConfig,
        environment_fingerprint: impl Into<String>,
        source_commit: impl Into<String>,
    ) -> Self {
        Self {
            runner,
            store: Arc::new(Mutex::new(store)),
            policy,
            environment_fingerprint: environment_fingerprint.into(),
            source_commit: source_commit.into(),
        }
    }

    /// Returns the configured [`SubprocessRunner`].
    pub fn runner(&self) -> &SubprocessRunner {
        &self.runner
    }

    /// Returns the shared [`KnowledgeStore`] handle.
    pub fn store(&self) -> &Arc<Mutex<KnowledgeStore>> {
        &self.store
    }

    /// Returns the active [`PolicyConfig`].
    pub fn policy(&self) -> &PolicyConfig {
        &self.policy
    }

    /// Returns the live `environment_fingerprint` recorded with runs.
    pub fn environment_fingerprint(&self) -> &str {
        &self.environment_fingerprint
    }

    /// Returns the git commit SHA recorded with runs.
    pub fn source_commit(&self) -> &str {
        &self.source_commit
    }

    /// Runs the baseline configuration from `plan`, checks thermal drift, and persists to `KnowledgeStore`.
    pub async fn run_baseline(
        &self,
        plan: &BenchmarkPlan,
    ) -> Result<BenchmarkMetrics, BenchmarkError> {
        self.run_single(
            plan,
            BenchmarkRole::Baseline,
            &plan.baseline_technique,
            None,
        )
        .await
    }

    /// Runs a candidate optimization technique, checks thermal drift, and persists to `KnowledgeStore`.
    pub async fn run_candidate(
        &self,
        plan: &BenchmarkPlan,
        technique: &str,
        aa_noise_cv_pct: Option<f64>,
    ) -> Result<BenchmarkMetrics, BenchmarkError> {
        self.run_single(plan, BenchmarkRole::Candidate, technique, aa_noise_cv_pct)
            .await
    }

    /// Runs >=2 identical baseline passes to quantify the A/A measurement noise floor.
    pub async fn run_aa_noise(
        &self,
        plan: &BenchmarkPlan,
    ) -> Result<AaNoiseResult, BenchmarkError> {
        let wp = WorkloadPayload::from_plan(plan, &self.policy);
        let repeats = plan.aa_noise_repeats.max(2);
        let req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "mode": "aa_noise",
                "workload": wp.workload,
                "technique": plan.baseline_technique,
                "plan_id": plan.plan_id,
                "repeats": repeats,
                "device": wp.device,
                "batch_size": wp.batch_size,
                "warmup_steps": wp.warmup_steps,
                "steps": wp.steps,
                "seed": wp.seed,
            }),
        );
        let timeout = plan_timeout(plan);
        let val = self
            .runner
            .execute(req, Some(plan), &self.policy, timeout, None)
            .await?;
        let mut res: AaNoiseResult = serde_json::from_value(val)
            .map_err(|e| BenchmarkError::Parse(PolicyEngine::redact_secrets(&e.to_string())))?;

        let mut any_thermal_drift = false;
        for run in &mut res.runs {
            if let Some(reason) = check_thermal_drift(run, &self.policy) {
                warn!(run_id = %run.run_id, "{reason}");
                if run.status == RunStatus::InvalidThermalDrift {
                    any_thermal_drift = true;
                }
            }
        }
        if any_thermal_drift {
            for run in &mut res.runs {
                run.aa_noise_cv_pct = None;
            }
        }
        for run in &res.runs {
            self.persist_run(run)?;
        }

        let completed_aa = res
            .runs
            .iter()
            .filter(|r| r.status == RunStatus::Completed)
            .count();
        if any_thermal_drift || completed_aa < 2 {
            return Err(BenchmarkError::InvalidPlan(format!(
                "A/A noise control invalidated: {completed_aa}/{} runs completed without thermal drift or failure",
                res.runs.len()
            )));
        }

        Ok(res)
    }

    /// Profiles the workload with `torch.profiler`, returning a [`ProfilerSummary`] and persisting a profile run.
    pub async fn profile_workload(
        &self,
        plan: &BenchmarkPlan,
        technique: &str,
        profile_steps: Option<u64>,
    ) -> Result<ProfilerSummary, BenchmarkError> {
        let wp = WorkloadPayload::from_plan(plan, &self.policy);
        let steps = profile_steps.unwrap_or_else(|| wp.steps.clamp(1, 5));
        let req = WorkerRequest::new(
            WorkerAction::Profile,
            serde_json::json!({
                "workload": wp.workload,
                "technique": technique,
                "device": wp.device,
                "batch_size": wp.batch_size,
                "warmup_steps": wp.warmup_steps,
                "profile_steps": steps,
                "seed": wp.seed,
            }),
        );
        let timeout = plan_timeout(plan);
        let val = self
            .runner
            .execute(req, Some(plan), &self.policy, timeout, None)
            .await?;

        let mut summary: ProfilerSummary = serde_json::from_value(val.clone())
            .map_err(|e| BenchmarkError::Parse(PolicyEngine::redact_secrets(&e.to_string())))?;
        enrich_profiler_summary(&mut summary, &val);

        let profile_run = BenchmarkMetrics {
            run_id: format!("prof-{}", Uuid::new_v4().simple()),
            plan_id: plan.plan_id.clone(),
            role: BenchmarkRole::Profile,
            technique: technique.to_string(),
            status: RunStatus::Completed,
            step_latency_median_ms: 0.0,
            step_latency_p95_ms: 0.0,
            samples_per_sec: 0.0,
            wall_clock_sec: 0.0,
            compile_time_sec: 0.0,
            peak_vram_allocated_mb: None,
            peak_vram_reserved_mb: None,
            aa_noise_cv_pct: None,
            gpu_telemetry: GpuTelemetry::default(),
            profiler_summary: Some(summary.clone()),
        };
        self.persist_run(&profile_run)?;

        Ok(summary)
    }

    /// Executes interleaved A -> B -> A -> B rounds to mitigate temporal/thermal drift.
    pub async fn run_interleaved_ab(
        &self,
        plan: &BenchmarkPlan,
        candidate_technique: &str,
        rounds: Option<u32>,
    ) -> Result<InterleavedAbResult, BenchmarkError> {
        let wp = WorkloadPayload::from_plan(plan, &self.policy);
        let eff_rounds = rounds.unwrap_or_else(|| plan.aa_noise_repeats.max(2));
        let req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "mode": "interleaved_ab",
                "workload": wp.workload,
                "baseline_technique": plan.baseline_technique,
                "candidate_technique": candidate_technique,
                "plan_id": plan.plan_id,
                "rounds": eff_rounds,
                "device": wp.device,
                "batch_size": wp.batch_size,
                "warmup_steps": wp.warmup_steps,
                "steps": wp.steps,
                "seed": wp.seed,
            }),
        );
        let timeout = plan_timeout(plan);
        let val = self
            .runner
            .execute(req, Some(plan), &self.policy, timeout, None)
            .await?;
        let mut res: InterleavedAbResult = serde_json::from_value(val)
            .map_err(|e| BenchmarkError::Parse(PolicyEngine::redact_secrets(&e.to_string())))?;

        for run in &mut res.baseline_runs {
            if let Some(reason) = check_thermal_drift(run, &self.policy) {
                warn!(run_id = %run.run_id, "{reason}");
            }
        }
        for run in &mut res.candidate_runs {
            if let Some(reason) = check_thermal_drift(run, &self.policy) {
                warn!(run_id = %run.run_id, "{reason}");
            }
        }
        for run in &mut res.runs {
            if let Some(reason) = check_thermal_drift(run, &self.policy) {
                warn!(run_id = %run.run_id, "{reason}");
            }
        }

        let any_invalid = res
            .baseline_runs
            .iter()
            .chain(res.candidate_runs.iter())
            .chain(res.runs.iter())
            .any(|r| r.status != RunStatus::Completed);
        if any_invalid {
            res.measured_speedup = None;
            res.aa_noise_cv_pct = None;
            for run in res
                .baseline_runs
                .iter_mut()
                .chain(res.candidate_runs.iter_mut())
                .chain(res.runs.iter_mut())
            {
                run.aa_noise_cv_pct = None;
            }
        }

        for run in &res.runs {
            self.persist_run(run)?;
        }

        Ok(res)
    }

    async fn run_single(
        &self,
        plan: &BenchmarkPlan,
        role: BenchmarkRole,
        technique: &str,
        aa_noise_cv_pct: Option<f64>,
    ) -> Result<BenchmarkMetrics, BenchmarkError> {
        let wp = WorkloadPayload::from_plan(plan, &self.policy);
        let run_id = format!("run-{}", Uuid::new_v4().simple());
        let role_str = match role {
            BenchmarkRole::Baseline => "baseline",
            BenchmarkRole::AaNoise => "aa_noise",
            BenchmarkRole::Candidate => "candidate",
            BenchmarkRole::Profile => "profile",
        };
        let req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "mode": "single",
                "workload": wp.workload,
                "technique": technique,
                "plan_id": plan.plan_id,
                "run_id": run_id,
                "role": role_str,
                "device": wp.device,
                "batch_size": wp.batch_size,
                "warmup_steps": wp.warmup_steps,
                "steps": wp.steps,
                "seed": wp.seed,
                "aa_noise_cv_pct": aa_noise_cv_pct,
            }),
        );
        let timeout = plan_timeout(plan);
        let val = self
            .runner
            .execute(req, Some(plan), &self.policy, timeout, Some(&run_id))
            .await?;

        let mut metrics: BenchmarkMetrics = serde_json::from_value(val)
            .map_err(|e| BenchmarkError::Parse(PolicyEngine::redact_secrets(&e.to_string())))?;

        if let Some(reason) = check_thermal_drift(&mut metrics, &self.policy) {
            warn!(run_id = %metrics.run_id, "{reason}");
        }
        self.persist_run(&metrics)?;
        Ok(metrics)
    }

    fn persist_run(&self, metrics: &BenchmarkMetrics) -> Result<(), BenchmarkError> {
        let guard = self.store.lock().expect("knowledge store mutex poisoned");
        guard.save_run(metrics, &self.environment_fingerprint, &self.source_commit)?;
        let _ = Utc::now();
        Ok(())
    }
}

struct WorkloadPayload {
    workload: String,
    device: String,
    batch_size: Option<u64>,
    warmup_steps: u64,
    steps: u64,
    seed: u64,
}

impl WorkloadPayload {
    fn from_plan(plan: &BenchmarkPlan, policy: &PolicyConfig) -> Self {
        let (workload, batch_size, warmup_steps, steps, seed) = match &plan.workload {
            WorkloadRef::Id(id) => (id.clone(), None, 2, 8, 42),
            WorkloadRef::Spec(spec) => {
                let target = spec.entry_module.clone().unwrap_or_else(|| spec.id.clone());
                (
                    target,
                    Some(spec.batch_size),
                    spec.warmup_steps,
                    spec.steps,
                    spec.seed,
                )
            }
        };

        let device = if plan.target_gpu.eq_ignore_ascii_case("cpu")
            || policy.force_device.eq_ignore_ascii_case("cpu")
        {
            "cpu".to_string()
        } else if plan.gpu_authorized {
            "cuda".to_string()
        } else {
            "auto".to_string()
        };

        Self {
            workload,
            device,
            batch_size,
            warmup_steps,
            steps,
            seed,
        }
    }
}

fn plan_timeout(plan: &BenchmarkPlan) -> Option<Duration> {
    if plan.budget.max_duration_sec.is_finite() && plan.budget.max_duration_sec > 0.0 {
        Some(Duration::from_secs_f64(plan.budget.max_duration_sec))
    } else {
        None
    }
}

fn enrich_profiler_summary(summary: &mut ProfilerSummary, raw: &serde_json::Value) {
    if summary.top_ops.is_empty()
        && let Some(ops) = raw.get("top_operators").and_then(|v| v.as_array())
    {
        summary.top_ops = ops
            .iter()
            .filter_map(|item| {
                item.get("name")
                    .and_then(|n| n.as_str())
                    .map(ToString::to_string)
            })
            .collect();
    }
    if summary.cpu_time_pct.is_none()
        && let Some(pct) = raw
            .get("compute_vs_overhead")
            .and_then(|v| v.get("compute_pct"))
            .and_then(|v| v.as_f64())
    {
        summary.cpu_time_pct = Some(pct);
    }
}
