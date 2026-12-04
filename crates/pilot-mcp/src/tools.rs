//! Typed input/output schemas and tool execution handlers for the 9 MCP tools.

use pilot_benchmark::{
    AaNoiseResult, BenchmarkController, compare_runs_with_policy, detect_git_commit,
    plan_benchmark_with_roi, render_json_report, render_markdown_report,
};
use pilot_core::{
    BenchmarkMetrics, BenchmarkPlan, BenchmarkRole, BudgetSpec, EnvironmentKind,
    EnvironmentSnapshot, EvidenceRecord, EvidenceStatus, HardwareProfile, InspectionReport,
    PolicyConfig, PolicyDecision, PolicyEngine, ProfilerSummary, RecommendationReport, RoiEstimate,
    RunComparison, RunStatus, ValidationReport, WorkloadRef, WorkloadSpec, inspect_project,
    load_plan, load_workload, recommend_optimizations, save_plan,
};
use pilot_hardware::{detect_environment, resolve_hardware_profile};
use pilot_knowledge::{KnowledgeStore, StoredRun};
use pilot_runner::{ActiveRun, PythonDiscovery, RunRegistry, SubprocessRunner};
use pilot_validation::ValidationController;
use rmcp::ErrorData;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Shared configuration and runtime state for [`crate::ComputePilotMcpServer`].
#[derive(Clone)]
pub struct McpServerState {
    pub repo_root: PathBuf,
    pub db_path: PathBuf,
    pub policy: PolicyConfig,
    pub run_registry: RunRegistry,
}

impl McpServerState {
    /// Creates a new [`McpServerState`] and ensures the SQLite store schema is initialized.
    pub fn new(
        repo_root: impl Into<PathBuf>,
        db_path: impl Into<PathBuf>,
        policy: PolicyConfig,
    ) -> anyhow::Result<Self> {
        let repo_root = repo_root.into();
        let db_path = db_path.into();
        KnowledgeStore::open(&db_path)?;
        Ok(Self {
            repo_root,
            db_path,
            policy,
            run_registry: RunRegistry::new(),
        })
    }

    /// Discovers the ComputePilot repository root starting from `start`.
    pub fn discover_repo_root(start: &Path) -> PathBuf {
        for ancestor in start.ancestors() {
            if ancestor.join("python").join("computepilot_worker").is_dir()
                && ancestor.join("Cargo.toml").is_file()
            {
                return ancestor.to_path_buf();
            }
        }
        start.to_path_buf()
    }

    /// Opens the persistent [`KnowledgeStore`].
    pub fn open_store(&self) -> Result<KnowledgeStore, ErrorData> {
        KnowledgeStore::open(&self.db_path)
            .map_err(|e| internal_error(format!("failed to open knowledge store: {e}")))
    }

    /// Builds a [`SubprocessRunner`] wired to this server's [`RunRegistry`].
    pub fn make_runner(&self) -> SubprocessRunner {
        let discovery = PythonDiscovery::discover(&self.repo_root);
        let timeout_sec =
            if self.policy.max_duration_sec.is_finite() && self.policy.max_duration_sec > 0.0 {
                self.policy.max_duration_sec
            } else {
                300.0
            };
        SubprocessRunner::with_registry(
            discovery,
            self.run_registry.clone(),
            Duration::from_secs_f64(timeout_sec),
        )
    }

    /// Resolves the `profiles` directory under `repo_root` if it exists.
    pub fn profiles_dir(&self) -> Option<PathBuf> {
        let p = self.repo_root.join("profiles");
        p.is_dir().then_some(p)
    }

    /// Resolves the `profiles/hardware` directory under `repo_root` if it exists.
    pub fn hardware_profiles_dir(&self) -> Option<PathBuf> {
        let p = self.repo_root.join("profiles").join("hardware");
        p.is_dir().then_some(p)
    }
}

/// JSON-schema-enabled view of [`AaNoiseResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AaNoiseOutput {
    pub plan_id: String,
    pub repeats: u32,
    pub aa_noise_cv_pct: f64,
    pub relative_drift_pct: f64,
    pub median_latencies_ms: Vec<f64>,
    pub runs: Vec<BenchmarkMetrics>,
}

impl From<AaNoiseResult> for AaNoiseOutput {
    fn from(value: AaNoiseResult) -> Self {
        Self {
            plan_id: value.plan_id,
            repeats: value.repeats,
            aa_noise_cv_pct: value.aa_noise_cv_pct,
            relative_drift_pct: value.relative_drift_pct,
            median_latencies_ms: value.median_latencies_ms,
            runs: value.runs,
        }
    }
}

/// JSON-schema-enabled view of [`ActiveRun`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ActiveRunView {
    pub run_id: String,
    pub request_id: String,
    pub action: String,
    pub status: RunStatus,
    pub started_at: String,
    pub finished_at: Option<String>,
    pub pid: Option<u32>,
    pub message: Option<String>,
}

impl From<ActiveRun> for ActiveRunView {
    fn from(value: ActiveRun) -> Self {
        Self {
            run_id: value.run_id,
            request_id: value.request_id,
            action: value.action.to_string(),
            status: value.status,
            started_at: value.started_at,
            finished_at: value.finished_at,
            pid: value.pid,
            message: value.message,
        }
    }
}

/// JSON-schema-enabled view of [`StoredRun`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StoredRunView {
    pub metrics: BenchmarkMetrics,
    pub environment_fingerprint: String,
    pub source_commit: String,
    pub created_at: String,
}

impl From<StoredRun> for StoredRunView {
    fn from(value: StoredRun) -> Self {
        Self {
            metrics: value.metrics,
            environment_fingerprint: value.environment_fingerprint,
            source_commit: value.source_commit,
            created_at: value.created_at,
        }
    }
}

/// Input parameters for `detect_environment`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct DetectEnvironmentInput {
    /// Optional path to a directory containing `hardware/` and `environments/` profile TOMLs.
    #[serde(default)]
    pub profiles_dir: Option<String>,
    /// Optional target GPU/architecture override (e.g., "T4", "ampere", "cpu").
    #[serde(default)]
    pub target_gpu: Option<String>,
}

/// Output of `detect_environment`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DetectEnvironmentOutput {
    pub snapshot: EnvironmentSnapshot,
    pub resolved_profile: HardwareProfile,
}

/// Input parameters for `inspect_project`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct InspectProjectInput {
    /// Filesystem path to the Python project directory to audit read-only.
    pub path: String,
}

/// Output of `inspect_project`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct InspectProjectOutput {
    pub report: InspectionReport,
}

/// Input parameters for `recommend_optimizations`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct RecommendOptimizationsInput {
    /// Optional target GPU/architecture query (e.g., "T4", "L4", "A100", "cpu", "auto").
    #[serde(default)]
    pub target_gpu: Option<String>,
    /// Optional path to a Python project directory for static AST-informed recommendations.
    #[serde(default)]
    pub project_path: Option<String>,
    /// Optional workload kind (e.g., "vanilla_ddpm", "conditional_ddpm", "segmentation_unet").
    #[serde(default)]
    pub workload_kind: Option<String>,
    /// Preserve scientific training protocol (default: policy value, usually true).
    #[serde(default)]
    pub preserve_protocol: Option<bool>,
}

/// Output of `recommend_optimizations`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RecommendOptimizationsOutput {
    pub report: RecommendationReport,
}

/// Input parameters for `plan_benchmark`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct PlanBenchmarkInput {
    /// Path to a workload TOML or JSON file (`schemas/workload.schema.json`).
    #[serde(default)]
    pub workload_path: Option<String>,
    /// Inline workload specification (used if `workload_path` is omitted).
    #[serde(default)]
    pub workload: Option<WorkloadSpec>,
    /// Fallback workload ID string if neither `workload_path` nor `workload` is given.
    #[serde(default)]
    pub workload_id: Option<String>,
    /// Target device or GPU architecture (default: "cpu").
    #[serde(default)]
    pub target_gpu: Option<String>,
    /// Target environment ("local", "wsl", "colab", "kaggle", "modal").
    #[serde(default)]
    pub environment: Option<EnvironmentKind>,
    /// Candidate optimization techniques to evaluate.
    #[serde(default)]
    pub techniques: Vec<String>,
    /// Explicit GPU authorization opt-in (default-deny: false).
    #[serde(default)]
    pub authorize_gpu: Option<bool>,
    /// Maximum allowed duration in seconds (capped by policy).
    #[serde(default)]
    pub max_duration_sec: Option<f64>,
    /// Maximum allowed cloud/compute spend in USD (default: 0.0, capped by policy).
    #[serde(default)]
    pub max_cost_usd: Option<f64>,
    /// Planned training duration in hours for ROI modeling (default: 1.0).
    #[serde(default)]
    pub planned_training_hours: Option<f64>,
    /// Expected speedup percentage for ROI modeling (default: 10.0).
    #[serde(default)]
    pub expected_speedup_pct: Option<f64>,
    /// Optional file path where the frozen plan JSON/TOML will be written.
    #[serde(default)]
    pub output_path: Option<String>,
}

/// Output of `plan_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PlanBenchmarkOutput {
    pub plan: BenchmarkPlan,
    pub roi: RoiEstimate,
    pub policy_decision: PolicyDecision,
}

/// Input parameters for `run_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RunBenchmarkInput {
    /// Path to a frozen benchmark plan JSON/TOML file.
    #[serde(default)]
    pub plan_path: Option<String>,
    /// Inline benchmark plan (used if `plan_path` is omitted).
    #[serde(default)]
    pub plan: Option<BenchmarkPlan>,
    /// Execution mode: "baseline", "aa_noise", "candidate", or "profile".
    pub mode: String,
    /// Candidate or profile technique name (defaults to first candidate in plan).
    #[serde(default)]
    pub technique: Option<String>,
    /// Optional A/A noise CV (%) measured from an earlier `aa_noise` run.
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
    /// Optional override for A/A noise repeat count (capped by policy).
    #[serde(default)]
    pub repeats: Option<u32>,
    /// Explicit GPU authorization override (default-deny unless true AND bounded budget).
    #[serde(default)]
    pub authorize_gpu: Option<bool>,
    /// Optional profiling step count when `mode = "profile"`.
    #[serde(default)]
    pub profile_steps: Option<u64>,
}

/// Output of `run_benchmark`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct RunBenchmarkOutput {
    pub mode: String,
    #[serde(default)]
    pub run: Option<BenchmarkMetrics>,
    #[serde(default)]
    pub aa_noise: Option<AaNoiseOutput>,
    #[serde(default)]
    pub profiler_summary: Option<ProfilerSummary>,
}

/// Input parameters for `validate_candidate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ValidateCandidateInput {
    /// Path to the benchmark plan JSON/TOML file.
    #[serde(default)]
    pub plan_path: Option<String>,
    /// Inline benchmark plan (used if `plan_path` is omitted).
    #[serde(default)]
    pub plan: Option<BenchmarkPlan>,
    /// Candidate run ID to validate.
    pub run_id: String,
    /// Baseline run ID to compare against.
    pub baseline_run_id: String,
    /// Candidate technique name (inferred from stored run or plan if omitted).
    #[serde(default)]
    pub candidate_technique: Option<String>,
    /// Number of short-horizon convergence steps for G3 (default: 5).
    #[serde(default)]
    pub g3_steps: Option<u64>,
    /// Optional A/A noise CV (%) for G5 evaluation.
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
}

/// Output of `validate_candidate`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ValidateCandidateOutput {
    pub report: ValidationReport,
}

/// Input parameters for `compare_and_report`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CompareAndReportInput {
    /// Baseline run ID in the knowledge store.
    pub baseline_run_id: String,
    /// Candidate run ID in the knowledge store.
    pub candidate_run_id: String,
    /// Optional A/A noise CV (%) override.
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
    /// Report format: "markdown", "json", or "both" (default: "markdown").
    #[serde(default)]
    pub format: Option<String>,
}

/// Output of `compare_and_report`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CompareAndReportOutput {
    pub comparison: RunComparison,
    #[serde(default)]
    pub validation: Option<ValidationReport>,
    #[serde(default)]
    pub markdown_report: Option<String>,
    #[serde(default)]
    pub json_report: Option<String>,
}

/// Input parameters for `query_knowledge`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct QueryKnowledgeInput {
    /// Optional full-text search query (FTS5).
    #[serde(default)]
    pub query: Option<String>,
    /// Optional GPU architecture filter (e.g., "turing", "ampere", "ada", "cpu").
    #[serde(default)]
    pub gpu_architecture: Option<String>,
    /// Optional workload identifier filter.
    #[serde(default)]
    pub workload: Option<String>,
    /// Optional evidence status filter ("validated", "provisional", "failed", "invalidated").
    #[serde(default)]
    pub status: Option<String>,
    /// Maximum records to return (default: 20).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Output of `query_knowledge`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct QueryKnowledgeOutput {
    pub count: usize,
    pub records: Vec<EvidenceRecord>,
}

/// Input parameters for `manage_run`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ManageRunInput {
    /// Action to perform: "status" or "cancel".
    pub action: String,
    /// Optional run ID (required for "cancel"; optional filter for "status").
    #[serde(default)]
    pub run_id: Option<String>,
}

/// Output of `manage_run`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ManageRunOutput {
    pub action: String,
    #[serde(default)]
    pub active_run: Option<ActiveRunView>,
    #[serde(default)]
    pub stored_run: Option<StoredRunView>,
    #[serde(default)]
    pub active_runs: Vec<ActiveRunView>,
    #[serde(default)]
    pub recent_stored_runs: Vec<StoredRunView>,
}

pub fn handle_detect_environment(
    state: &McpServerState,
    input: DetectEnvironmentInput,
) -> Result<DetectEnvironmentOutput, ErrorData> {
    let custom_profiles = input.profiles_dir.as_deref().map(PathBuf::from);
    let profiles_dir = custom_profiles.or_else(|| state.profiles_dir());
    let snapshot = detect_environment(profiles_dir.as_deref());

    let hw_dir = input
        .profiles_dir
        .as_deref()
        .map(|p| Path::new(p).join("hardware"))
        .filter(|p| p.is_dir())
        .or_else(|| state.hardware_profiles_dir());

    let query = input
        .target_gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    let resolved_profile = if query.is_some() {
        resolve_hardware_profile(query, None, hw_dir.as_deref())
    } else {
        snapshot.hardware_profile.clone()
    };

    Ok(DetectEnvironmentOutput {
        snapshot,
        resolved_profile,
    })
}

pub fn handle_inspect_project(
    input: InspectProjectInput,
) -> Result<InspectProjectOutput, ErrorData> {
    let trimmed = input.path.trim();
    if trimmed.is_empty() {
        return Err(ErrorData::invalid_params(
            "project `path` must not be empty",
            None,
        ));
    }
    let report = inspect_project(Path::new(trimmed));
    Ok(InspectProjectOutput { report })
}

pub fn handle_recommend_optimizations(
    state: &McpServerState,
    input: RecommendOptimizationsInput,
) -> Result<RecommendOptimizationsOutput, ErrorData> {
    let env_dir = state.profiles_dir();
    let hw_dir = state.hardware_profiles_dir();
    let snapshot = detect_environment(env_dir.as_deref());

    let query = input
        .target_gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    let hardware = if query.is_some() {
        resolve_hardware_profile(query, None, hw_dir.as_deref())
    } else {
        snapshot.hardware_profile
    };

    let inspection = input
        .project_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| inspect_project(Path::new(p)));

    let preserve = input
        .preserve_protocol
        .unwrap_or(state.policy.preserve_training_protocol);
    let report = recommend_optimizations(
        &hardware,
        inspection.as_ref(),
        input.workload_kind.as_deref(),
        preserve,
    );

    Ok(RecommendOptimizationsOutput { report })
}

pub fn handle_plan_benchmark(
    state: &McpServerState,
    input: PlanBenchmarkInput,
) -> Result<PlanBenchmarkOutput, ErrorData> {
    let workload_ref = if let Some(path) = input
        .workload_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let spec = load_workload(Path::new(path)).map_err(|e| {
            ErrorData::invalid_params(
                PolicyEngine::redact_secrets(&format!("failed to load workload: {e}")),
                None,
            )
        })?;
        WorkloadRef::Spec(Box::new(spec))
    } else if let Some(spec) = input.workload {
        WorkloadRef::Spec(Box::new(spec))
    } else if let Some(id) = input
        .workload_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        WorkloadRef::Id(id.to_string())
    } else {
        return Err(ErrorData::invalid_params(
            "provide `workload_path`, `workload`, or `workload_id`",
            None,
        ));
    };

    let target_gpu = input
        .target_gpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("cpu")
        .to_string();

    let environment = input.environment.unwrap_or(EnvironmentKind::Local);

    let max_duration_sec = input
        .max_duration_sec
        .unwrap_or(state.policy.max_duration_sec.min(300.0))
        .min(state.policy.max_duration_sec);
    let max_cost_usd = input.max_cost_usd.unwrap_or(0.0);

    let budget = BudgetSpec {
        max_duration_sec,
        max_cost_usd,
        planned_training_hours: input.planned_training_hours.unwrap_or(1.0),
        expected_speedup_pct: input.expected_speedup_pct.unwrap_or(10.0),
    };

    let mut effective_policy = state.policy.clone();
    effective_policy.authorize_gpu = input.authorize_gpu == Some(true)
        && effective_policy.allow_gpu_execution
        && !effective_policy.name.eq_ignore_ascii_case("cpu-only");

    let (plan, roi) = plan_benchmark_with_roi(
        workload_ref,
        target_gpu,
        environment,
        input.techniques,
        &effective_policy,
        budget,
    );

    let policy_decision = if plan.target_gpu.eq_ignore_ascii_case("cpu") {
        PolicyDecision::allow("CPU benchmark plan does not require GPU authorization")
    } else {
        PolicyEngine::check_gpu_authorization(&plan, &effective_policy)
    };

    if let Some(out_path) = input
        .output_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let path = Path::new(out_path);
        let write_decision = PolicyEngine::check_path_writable(path, &state.policy);
        if !write_decision.is_allowed() {
            return Err(ErrorData::invalid_params(
                write_decision.reasons.join("; "),
                None,
            ));
        }
        save_plan(&plan, path)
            .map_err(|e| internal_error(format!("failed to save benchmark plan: {e}")))?;
    }

    Ok(PlanBenchmarkOutput {
        plan,
        roi,
        policy_decision,
    })
}

pub async fn handle_run_benchmark(
    state: &McpServerState,
    input: RunBenchmarkInput,
) -> Result<RunBenchmarkOutput, ErrorData> {
    let mut plan = load_plan_arg(input.plan_path.as_deref(), input.plan)?;

    let mut effective_policy = state.policy.clone();
    match input.authorize_gpu {
        Some(true) => {
            if !effective_policy.allow_gpu_execution
                || effective_policy.name.eq_ignore_ascii_case("cpu-only")
                || effective_policy.force_device.eq_ignore_ascii_case("cpu")
            {
                return Err(ErrorData::invalid_params(
                    format!(
                        "Policy '{}' forbids GPU execution (cpu-only mode enforced)",
                        effective_policy.name
                    ),
                    None,
                ));
            }
            effective_policy.authorize_gpu = true;
            plan.gpu_authorized = true;
        }
        Some(false) => {
            effective_policy.authorize_gpu = false;
            plan.gpu_authorized = false;
        }
        None => {
            if plan.gpu_authorized {
                effective_policy.authorize_gpu = true;
            }
        }
    }

    // Strict default-deny GPU policy check:
    // - If targeting non-CPU GPU or `gpu_authorized` is requested, verify `PolicyEngine::check_gpu_authorization`.
    // - If targeting `"auto"` without explicit authorization, clamp execution to CPU.
    let target_lower = plan.target_gpu.trim().to_ascii_lowercase();
    if target_lower == "auto" && !plan.gpu_authorized {
        effective_policy.force_device = "cpu".to_string();
    } else if target_lower != "cpu" {
        let decision = PolicyEngine::check_gpu_authorization(&plan, &effective_policy);
        if !decision.is_allowed() {
            return Err(ErrorData::invalid_params(
                PolicyEngine::redact_secrets(&decision.reasons.join("; ")),
                None,
            ));
        }
    }

    if let Some(repeats) = input.repeats {
        plan.aa_noise_repeats = repeats
            .max(2)
            .min(effective_policy.max_aa_noise_repeats.max(2));
    }

    let store = state.open_store()?;
    let env = detect_environment(state.profiles_dir().as_deref());
    let commit = detect_git_commit(&state.repo_root);
    let controller = BenchmarkController::with_provenance(
        state.make_runner(),
        store,
        effective_policy,
        env.environment_fingerprint,
        commit,
    );

    let mode = input.mode.trim().to_ascii_lowercase();
    match mode.as_str() {
        "baseline" => {
            let run = controller
                .run_baseline(&plan)
                .await
                .map_err(map_benchmark_error)?;
            Ok(RunBenchmarkOutput {
                mode,
                run: Some(run),
                aa_noise: None,
                profiler_summary: None,
            })
        }
        "aa_noise" => {
            let aa = controller
                .run_aa_noise(&plan)
                .await
                .map_err(map_benchmark_error)?;
            Ok(RunBenchmarkOutput {
                mode,
                run: None,
                aa_noise: Some(aa.into()),
                profiler_summary: None,
            })
        }
        "candidate" => {
            let technique = input
                .technique
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .or_else(|| plan.candidate_techniques.first().cloned())
                .ok_or_else(|| {
                    ErrorData::invalid_params(
                        "candidate mode requires `technique` or non-empty `plan.candidate_techniques`",
                        None,
                    )
                })?;
            let run = controller
                .run_candidate(&plan, &technique, input.aa_noise_cv_pct)
                .await
                .map_err(map_benchmark_error)?;
            Ok(RunBenchmarkOutput {
                mode,
                run: Some(run),
                aa_noise: None,
                profiler_summary: None,
            })
        }
        "profile" => {
            let technique = input
                .technique
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&plan.baseline_technique)
                .to_string();
            let summary = controller
                .profile_workload(&plan, &technique, input.profile_steps)
                .await
                .map_err(map_benchmark_error)?;
            Ok(RunBenchmarkOutput {
                mode,
                run: None,
                aa_noise: None,
                profiler_summary: Some(summary),
            })
        }
        other => Err(ErrorData::invalid_params(
            format!(
                "unsupported benchmark mode '{other}'; expected one of: baseline, aa_noise, candidate, profile"
            ),
            None,
        )),
    }
}

pub async fn handle_validate_candidate(
    state: &McpServerState,
    input: ValidateCandidateInput,
) -> Result<ValidateCandidateOutput, ErrorData> {
    let plan = load_plan_arg(input.plan_path.as_deref(), input.plan)?;
    let store = state.open_store()?;

    let cand_run = store
        .get_run(&input.run_id)
        .map_err(|e| internal_error(format!("failed to read candidate run: {e}")))?;
    let base_run = store
        .get_run(&input.baseline_run_id)
        .map_err(|e| internal_error(format!("failed to read baseline run: {e}")))?;

    let technique = input
        .candidate_technique
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| cand_run.as_ref().map(|r| r.metrics.technique.clone()))
        .or_else(|| plan.candidate_techniques.first().cloned())
        .ok_or_else(|| {
            ErrorData::invalid_params(
                "could not determine `candidate_technique` from input, stored run, or plan",
                None,
            )
        })?;

    let stored_aa_cv = match (base_run.as_ref(), cand_run.as_ref()) {
        (Some(base), Some(cand))
            if base.metrics.plan_id == cand.metrics.plan_id
                && cand.metrics.plan_id == plan.plan_id
                && base.environment_fingerprint == cand.environment_fingerprint =>
        {
            let plan_runs = store.list_runs(Some(&plan.plan_id), 200).map_err(|e| {
                internal_error(format!("failed to read stored A/A noise runs: {e}"))
            })?;
            plan_runs
                .iter()
                .find(|r| {
                    r.metrics.role == BenchmarkRole::AaNoise
                        && r.metrics.status == RunStatus::Completed
                        && r.metrics.plan_id == plan.plan_id
                        && r.environment_fingerprint == cand.environment_fingerprint
                        && r.metrics.aa_noise_cv_pct.is_some_and(f64::is_finite)
                })
                .and_then(|r| r.metrics.aa_noise_cv_pct)
        }
        _ => None,
    };

    // Never trust unverified caller-supplied aa_noise_cv_pct when no stored AaNoise run exists.
    let base_metrics_bound = base_run.as_ref().map(|r| {
        let mut m = r.metrics.clone();
        if stored_aa_cv.is_none() {
            m.aa_noise_cv_pct = None;
        }
        m
    });
    let cand_metrics_bound = cand_run.as_ref().map(|r| {
        let mut m = r.metrics.clone();
        if stored_aa_cv.is_none() {
            m.aa_noise_cv_pct = None;
        }
        m
    });

    let mut effective_policy = state.policy.clone();
    if plan.target_gpu.eq_ignore_ascii_case("auto") && !plan.gpu_authorized {
        effective_policy.force_device = "cpu".to_string();
    }

    let controller = ValidationController::new(state.make_runner(), effective_policy);
    let report = controller
        .validate_plan(
            &plan,
            &technique,
            &input.run_id,
            &input.baseline_run_id,
            input.g3_steps,
            base_metrics_bound.as_ref(),
            cand_metrics_bound.as_ref(),
            stored_aa_cv,
        )
        .await
        .map_err(|e| {
            let msg = PolicyEngine::redact_secrets(&e.to_string());
            ErrorData::internal_error(format!("validation failed: {msg}"), None)
        })?;

    store
        .save_validation(&report)
        .map_err(|e| internal_error(format!("failed to persist validation report: {e}")))?;

    Ok(ValidateCandidateOutput { report })
}

pub fn handle_compare_and_report(
    state: &McpServerState,
    input: CompareAndReportInput,
) -> Result<CompareAndReportOutput, ErrorData> {
    let store = state.open_store()?;
    let base = store
        .get_run(&input.baseline_run_id)
        .map_err(|e| internal_error(format!("failed to read baseline run: {e}")))?
        .ok_or_else(|| {
            ErrorData::invalid_params(
                format!(
                    "baseline run '{}' not found in store",
                    input.baseline_run_id
                ),
                None,
            )
        })?;

    let cand = store
        .get_run(&input.candidate_run_id)
        .map_err(|e| internal_error(format!("failed to read candidate run: {e}")))?
        .ok_or_else(|| {
            ErrorData::invalid_params(
                format!(
                    "candidate run '{}' not found in store",
                    input.candidate_run_id
                ),
                None,
            )
        })?;

    let validation = store
        .get_validation(&input.candidate_run_id)
        .map_err(|e| internal_error(format!("failed to read validation report: {e}")))?
        .map(|v| v.report);

    let comparison = compare_runs_with_policy(
        &base.metrics,
        &cand.metrics,
        input.aa_noise_cv_pct,
        &state.policy,
    );

    let fmt = input
        .format
        .as_deref()
        .unwrap_or("markdown")
        .trim()
        .to_ascii_lowercase();

    let env_snap = detect_environment(state.profiles_dir().as_deref());

    let markdown_report = if fmt == "markdown" || fmt == "both" {
        Some(render_markdown_report(
            &base.metrics,
            &cand.metrics,
            &comparison,
            validation.as_ref(),
            Some(&env_snap),
        ))
    } else {
        None
    };

    let json_report = if fmt == "json" || fmt == "both" {
        Some(
            render_json_report(
                &base.metrics,
                &cand.metrics,
                &comparison,
                validation.as_ref(),
                Some(&env_snap),
            )
            .map_err(|e| internal_error(format!("failed to render JSON report: {e}")))?,
        )
    } else {
        None
    };

    if fmt != "markdown" && fmt != "json" && fmt != "both" {
        return Err(ErrorData::invalid_params(
            format!("unsupported report format '{fmt}'; expected markdown, json, or both"),
            None,
        ));
    }

    Ok(CompareAndReportOutput {
        comparison,
        validation,
        markdown_report,
        json_report,
    })
}

pub fn handle_query_knowledge(
    state: &McpServerState,
    input: QueryKnowledgeInput,
) -> Result<QueryKnowledgeOutput, ErrorData> {
    let store = state.open_store()?;
    let status = match input
        .status
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(
            raw.parse::<EvidenceStatus>()
                .map_err(|e| ErrorData::invalid_params(e, None))?,
        ),
        None => None,
    };

    let records = store
        .search_knowledge(
            input.query.as_deref(),
            input.gpu_architecture.as_deref(),
            input.workload.as_deref(),
            status,
            input.limit.unwrap_or(20),
        )
        .map_err(|e| internal_error(format!("knowledge query failed: {e}")))?;

    Ok(QueryKnowledgeOutput {
        count: records.len(),
        records,
    })
}

pub fn handle_manage_run(
    state: &McpServerState,
    input: ManageRunInput,
) -> Result<ManageRunOutput, ErrorData> {
    let action = input.action.trim().to_ascii_lowercase();
    match action.as_str() {
        "status" => {
            let store = state.open_store()?;
            if let Some(run_id) = input
                .run_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let active_run = state.run_registry.get(run_id).map(Into::into);
                let stored_run = store
                    .get_run(run_id)
                    .map_err(|e| internal_error(format!("failed to query stored run: {e}")))?
                    .map(Into::into);
                Ok(ManageRunOutput {
                    action,
                    active_run,
                    stored_run,
                    active_runs: Vec::new(),
                    recent_stored_runs: Vec::new(),
                })
            } else {
                let active_runs = state
                    .run_registry
                    .list()
                    .into_iter()
                    .map(Into::into)
                    .collect();
                let recent_stored_runs = store
                    .list_runs(None, 20)
                    .map_err(|e| internal_error(format!("failed to list stored runs: {e}")))?
                    .into_iter()
                    .map(Into::into)
                    .collect();
                Ok(ManageRunOutput {
                    action,
                    active_run: None,
                    stored_run: None,
                    active_runs,
                    recent_stored_runs,
                })
            }
        }
        "cancel" => {
            let run_id = input
                .run_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    ErrorData::invalid_params("`run_id` is required when action is 'cancel'", None)
                })?;
            let cancelled = state
                .run_registry
                .cancel(run_id)
                .map_err(|e| ErrorData::invalid_params(format!("cancel failed: {e}"), None))?;
            Ok(ManageRunOutput {
                action,
                active_run: Some(cancelled.into()),
                stored_run: None,
                active_runs: Vec::new(),
                recent_stored_runs: Vec::new(),
            })
        }
        other => Err(ErrorData::invalid_params(
            format!("unsupported manage_run action '{other}'; expected 'status' or 'cancel'"),
            None,
        )),
    }
}

fn load_plan_arg(
    plan_path: Option<&str>,
    inline_plan: Option<BenchmarkPlan>,
) -> Result<BenchmarkPlan, ErrorData> {
    if let Some(path) = plan_path.map(str::trim).filter(|s| !s.is_empty()) {
        load_plan(Path::new(path)).map_err(|e| {
            ErrorData::invalid_params(
                PolicyEngine::redact_secrets(&format!("failed to load benchmark plan: {e}")),
                None,
            )
        })
    } else if let Some(plan) = inline_plan {
        Ok(plan)
    } else {
        Err(ErrorData::invalid_params(
            "either `plan_path` or `plan` must be provided",
            None,
        ))
    }
}

fn map_benchmark_error(err: pilot_benchmark::BenchmarkError) -> ErrorData {
    let msg = PolicyEngine::redact_secrets(&err.to_string());
    match err {
        pilot_benchmark::BenchmarkError::Runner(pilot_runner::RunnerError::PolicyDenied(_))
        | pilot_benchmark::BenchmarkError::InvalidPlan(_) => ErrorData::invalid_params(msg, None),
        _ => ErrorData::internal_error(msg, None),
    }
}

fn internal_error(msg: String) -> ErrorData {
    ErrorData::internal_error(PolicyEngine::redact_secrets(&msg), None)
}
