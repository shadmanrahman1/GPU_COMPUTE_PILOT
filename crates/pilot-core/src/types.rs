//! Core domain types for ComputePilot V2.
//!
//! All public structs and enums derive `Serialize`, `Deserialize`, and `JsonSchema`
//! and align with the JSON schemas in `schemas/*.schema.json` and profiles in `profiles/**/*.toml`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// Live or recorded NVIDIA GPU telemetry for a benchmark run.
///
/// Unavailable fields MUST remain `None` rather than being fabricated.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuTelemetry {
    /// GPU compute utilization percentage (0..=100).
    #[serde(default)]
    pub utilization_pct: Option<f64>,
    /// GPU die temperature in degrees Celsius.
    #[serde(default)]
    pub temperature_c: Option<f64>,
    /// GPU board power draw in Watts.
    #[serde(default)]
    pub power_w: Option<f64>,
    /// Streaming Multiprocessor (SM) clock at run start in MHz.
    #[serde(default)]
    pub clock_sm_mhz_start: Option<f64>,
    /// Streaming Multiprocessor (SM) clock at run end in MHz.
    #[serde(default)]
    pub clock_sm_mhz_end: Option<f64>,
}

/// Detected physical or virtualized GPU device metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuInfo {
    /// Zero-based device index.
    pub index: u32,
    /// Device model name (e.g. "NVIDIA L4", "Tesla T4").
    pub name: String,
    /// Optional NVIDIA UUID.
    #[serde(default)]
    pub uuid: Option<String>,
    /// CUDA compute capability string (e.g. "8.9").
    #[serde(default)]
    pub compute_capability: Option<String>,
    /// Parsed CUDA compute capability major version.
    #[serde(default)]
    pub compute_major: Option<u32>,
    /// Parsed CUDA compute capability minor version.
    #[serde(default)]
    pub compute_minor: Option<u32>,
    /// Inferred GPU architecture family (e.g. "ada", "ampere", "turing", "hopper").
    pub architecture: String,
    /// Total device VRAM in MiB/MB.
    #[serde(default)]
    pub total_vram_mb: Option<u64>,
    /// Currently free device VRAM in MiB/MB.
    #[serde(default)]
    pub free_vram_mb: Option<u64>,
    /// Instantaneous GPU utilization percentage.
    #[serde(default)]
    pub utilization_pct: Option<f64>,
    /// Instantaneous GPU temperature in Celsius.
    #[serde(default)]
    pub temperature_c: Option<f64>,
    /// Instantaneous GPU power draw in Watts.
    #[serde(default)]
    pub power_w: Option<f64>,
    /// Instantaneous SM clock in MHz.
    #[serde(default)]
    pub clock_sm_mhz: Option<f64>,
    /// Installed NVIDIA driver version string.
    #[serde(default)]
    pub driver_version: Option<String>,
}

/// Host operating system, CPU, memory, disk, and software runtime info.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SystemInfo {
    /// Operating system name (e.g. "Ubuntu", "Linux").
    pub os_name: String,
    /// Operating system version string.
    #[serde(default)]
    pub os_version: Option<String>,
    /// Kernel version string.
    #[serde(default)]
    pub kernel_version: Option<String>,
    /// CPU instruction set architecture (e.g. "x86_64", "aarch64").
    pub arch: String,
    /// System hostname if available.
    #[serde(default)]
    pub hostname: Option<String>,
    /// CPU brand/model string.
    pub cpu_brand: String,
    /// Number of logical CPU threads.
    pub logical_cores: usize,
    /// Number of physical CPU cores if reported.
    #[serde(default)]
    pub physical_cores: Option<usize>,
    /// Total host RAM in MiB.
    pub total_ram_mb: u64,
    /// Available host RAM in MiB.
    pub available_ram_mb: u64,
    /// Free disk space on the primary filesystem in MiB.
    #[serde(default)]
    pub disk_free_mb: Option<u64>,
    /// Whether execution is running inside Windows Subsystem for Linux (WSL).
    pub is_wsl: bool,
    /// Detected Python interpreter version.
    #[serde(default)]
    pub python_version: Option<String>,
    /// Detected PyTorch CUDA runtime version.
    #[serde(default)]
    pub cuda_version: Option<String>,
    /// Detected PyTorch version.
    #[serde(default)]
    pub pytorch_version: Option<String>,
}

/// Boolean capability flags derived from hardware architecture and runtime probes.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HardwareCapabilities {
    /// Supported numerical precision identifiers (e.g. ["fp32", "fp16", "bf16", "tf32"]).
    #[serde(default)]
    pub supported_precisions: Vec<String>,
    /// Whether hardware supports accelerated FP16.
    pub fp16: bool,
    /// Whether hardware supports native BF16 tensor cores (SM >= 8.0).
    pub bf16: bool,
    /// Whether hardware supports TF32 tensor cores (SM >= 8.0).
    pub tf32: bool,
    /// Whether FlashAttention-2 is supported (SM >= 8.0).
    pub flash_attention_2: bool,
    /// Whether `torch.compile` Inductor backend is supported.
    pub torch_compile: bool,
    /// Whether hardware tensor cores are available.
    pub tensor_cores: bool,
}

/// Resolved hardware architecture profile with optional runtime-detected overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct HardwareProfile {
    /// Architecture identifier (e.g. "turing", "ampere", "ada", "hopper", "cpu").
    pub architecture: String,
    /// Human-readable display name.
    pub display_name: String,
    /// Specific runtime-detected or target GPU model name, if known.
    #[serde(default)]
    pub gpu_model: Option<String>,
    /// Runtime-detected or effective CUDA compute capability (takes precedence over static bounds).
    #[serde(default)]
    pub compute_capability: Option<String>,
    /// Runtime-detected total VRAM in MiB (takes precedence over static assumptions).
    #[serde(default)]
    pub vram_mb: Option<u64>,
    /// Minimum compute capability for this architecture family.
    pub min_compute_capability: String,
    /// Maximum compute capability for this architecture family.
    pub max_compute_capability: String,
    /// Representative GPU models belonging to this architecture family.
    #[serde(default)]
    pub typical_gpus: Vec<String>,
    /// Precisions supported by this hardware profile.
    #[serde(default)]
    pub supported_precisions: Vec<String>,
    /// Whether FlashAttention-2 is supported.
    pub flash_attention_2: bool,
    /// Whether `torch.compile` is supported.
    pub torch_compile: bool,
    /// Thermal throttling warning threshold in degrees Celsius.
    pub thermal_throttle_warning_c: u32,
    /// Whether runtime evidence overrides static defaults.
    pub runtime_evidence_overrides: bool,
    /// Architecture-specific guidance notes.
    #[serde(default)]
    pub notes: String,
    /// Derived capability flags.
    #[serde(default)]
    pub capabilities: HardwareCapabilities,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            architecture: "cpu".to_string(),
            display_name: "CPU Fallback (No CUDA Accelerator)".to_string(),
            gpu_model: None,
            compute_capability: Some("0.0".to_string()),
            vram_mb: None,
            min_compute_capability: "0.0".to_string(),
            max_compute_capability: "0.0".to_string(),
            typical_gpus: vec![
                "CPU Fallback (x86_64)".to_string(),
                "CPU Fallback (arm64)".to_string(),
            ],
            supported_precisions: vec!["fp32".to_string()],
            flash_attention_2: false,
            torch_compile: true,
            thermal_throttle_warning_c: 90,
            runtime_evidence_overrides: true,
            notes: "CPU-only fallback profile.".to_string(),
            capabilities: HardwareCapabilities {
                supported_precisions: vec!["fp32".to_string()],
                fp16: false,
                bf16: false,
                tf32: false,
                flash_attention_2: false,
                torch_compile: true,
                tensor_cores: false,
            },
        }
    }
}

/// Execution environment profile kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentKind {
    #[default]
    Local,
    Wsl,
    Colab,
    Kaggle,
    Modal,
}

impl fmt::Display for EnvironmentKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local => write!(f, "local"),
            Self::Wsl => write!(f, "wsl"),
            Self::Colab => write!(f, "colab"),
            Self::Kaggle => write!(f, "kaggle"),
            Self::Modal => write!(f, "modal"),
        }
    }
}

impl FromStr for EnvironmentKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "local" => Ok(Self::Local),
            "wsl" | "wsl2" => Ok(Self::Wsl),
            "colab" => Ok(Self::Colab),
            "kaggle" => Ok(Self::Kaggle),
            "modal" => Ok(Self::Modal),
            other => Err(format!("unknown environment kind: {other}")),
        }
    }
}

/// Safety settings embedded in an environment profile TOML.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentSafetyConfig {
    #[serde(default = "default_true")]
    pub require_explicit_gpu_auth: bool,
    #[serde(default)]
    pub allow_remote_execution: bool,
    #[serde(default)]
    pub max_budget_usd: f64,
    #[serde(default = "default_true")]
    pub read_only_protected_paths: bool,
    #[serde(default = "default_true")]
    pub protect_credentials: bool,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Environment execution profile loaded from `profiles/environments/*.toml`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentProfile {
    pub environment: EnvironmentKind,
    pub display_name: String,
    pub execution_mode: String,
    pub default_timeout_sec: u64,
    pub gpu_authorized_default: bool,
    pub billing_model: String,
    #[serde(default)]
    pub safety: EnvironmentSafetyConfig,
    #[serde(default)]
    pub notes: Option<String>,
}

/// Complete detected host & accelerator environment snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EnvironmentSnapshot {
    /// Detected execution environment identifier ("local", "wsl", "colab", "kaggle", "modal").
    pub environment: EnvironmentKind,
    /// Host OS, CPU, RAM, disk, and runtime versions.
    pub system: SystemInfo,
    /// Detected NVIDIA GPUs (empty if CPU-only).
    #[serde(default)]
    pub gpus: Vec<GpuInfo>,
    /// Resolved hardware profile incorporating runtime overrides.
    pub hardware_profile: HardwareProfile,
    /// Matching environment profile if available.
    #[serde(default)]
    pub environment_profile: Option<EnvironmentProfile>,
    /// Deterministic SHA-256 fingerprint of OS + CPU + GPU + driver/runtime stack.
    pub environment_fingerprint: String,
    /// RFC 3339 detection timestamp.
    pub detected_at: String,
    /// Informational notes or fallback notices from probing.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Optimization tier hierarchy controlling safety vs. invasiveness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationTier {
    /// Tier 1: Execution/pipeline/data-loading optimizations preserving math.
    Tier1Execution,
    /// Tier 2: GPU compute/precision/compiler optimizations requiring numerical validation.
    Tier2GpuCompute,
    /// Tier 3: Experimental/architecture-specific/memory-tradeoff techniques.
    Tier3Experimental,
}

/// Risk classification for a finding or optimization recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// Zero or negligible mathematical impact.
    Low,
    /// May alter floating-point rounding or convergence; requires G0..G4 validation.
    Numerical,
    /// Experimental or shape-sensitive; requires careful isolated verification.
    Experimental,
}

/// A single static AST inspection finding in a Python project.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OptimizationFinding {
    /// Stable finding category identifier (e.g. "dataloader_num_workers").
    pub id: String,
    /// Short human-readable title.
    pub title: String,
    /// Detailed explanation of the detected bottleneck or gap.
    pub description: String,
    /// File path relative to inspected root (or absolute path).
    pub file: String,
    /// 1-indexed line number where the pattern was detected.
    pub line: usize,
    /// Severity level ("high", "medium", "low", "info").
    pub severity: String,
    /// Optimization tier.
    pub tier: OptimizationTier,
    /// Associated risk classification.
    pub risk: RiskLevel,
    /// Suggested remediation action.
    pub recommendation: String,
    /// Whether addressing this finding preserves the scientific training protocol.
    pub preserves_protocol: bool,
}

/// Static AST inspection report for a Python codebase.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct InspectionReport {
    /// Root path that was inspected.
    pub root_path: String,
    /// Total `.py` files discovered.
    pub files_scanned: usize,
    /// Python files successfully parsed into an AST.
    pub files_parsed: usize,
    /// Files skipped due to I/O, non-UTF8, or syntax errors.
    pub files_skipped: usize,
    /// Detected ML/scientific frameworks (e.g. "pytorch", "monai", "nibabel").
    #[serde(default)]
    pub detected_frameworks: Vec<String>,
    /// Inferred workload patterns (e.g. "training_loop", "segmentation_unet", "diffusion").
    #[serde(default)]
    pub detected_workloads: Vec<String>,
    /// Frozen/protected protocol markers found in code or repository files.
    #[serde(default)]
    pub protected_protocol_markers: Vec<String>,
    /// True if protocol preservation markers were detected.
    pub preserve_protocol_recommended: bool,
    /// AST-derived findings.
    #[serde(default)]
    pub findings: Vec<OptimizationFinding>,
    /// High-level optimization gaps summarized across the project.
    #[serde(default)]
    pub optimization_gaps: Vec<String>,
    /// Non-fatal warnings (e.g. skipped files or parse issues).
    #[serde(default)]
    pub warnings: Vec<String>,
}

/// Hardware-aware optimization recommendation.
///
/// `measured_speedup` MUST ALWAYS remain `None` until an empirical benchmark completes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Recommendation {
    /// Canonical technique identifier (e.g. "amp_fp16", "torch_compile").
    pub technique: String,
    /// Human-readable recommendation title.
    pub title: String,
    /// Optimization tier.
    pub tier: OptimizationTier,
    /// Risk classification.
    pub risk: RiskLevel,
    /// Hardware & inspection rationale.
    pub rationale: String,
    /// Whether empirical validation gates are required before acceptance.
    pub requires_validation: bool,
    /// Whether applying this technique preserves the training protocol.
    pub preserves_protocol: bool,
    /// Qualitative expected impact description (never a fabricated speedup number).
    pub expected_impact: String,
    /// Empirical speedup ratio; MUST always be `None` before benchmarking.
    pub measured_speedup: Option<f64>,
}

/// Technique explicitly excluded due to hardware incompatibility or policy constraints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ExcludedTechnique {
    /// Technique identifier.
    pub technique: String,
    /// Clear reason why the technique was excluded.
    pub reason: String,
    /// Optimization tier of the excluded technique.
    pub tier: OptimizationTier,
}

/// Complete recommendation report produced before benchmarking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecommendationReport {
    /// Target hardware architecture family.
    pub hardware_architecture: String,
    /// Target or detected GPU model if available.
    #[serde(default)]
    pub gpu_model: Option<String>,
    /// Workload classification if known.
    #[serde(default)]
    pub workload_kind: Option<String>,
    /// Whether protocol preservation was requested or inferred.
    pub preserve_protocol: bool,
    /// Ordered list of applicable recommendations (always with `measured_speedup: None`).
    #[serde(default)]
    pub recommendations: Vec<Recommendation>,
    /// Techniques excluded due to hardware or protocol constraints.
    #[serde(default)]
    pub excluded: Vec<ExcludedTechnique>,
    /// Contextual notes for the user or agent.
    #[serde(default)]
    pub notes: Vec<String>,
}

/// Workload family classification matching `schemas/workload.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadKind {
    VanillaDdpm,
    ConditionalDdpm,
    SegmentationUnet,
    Custom,
}

impl fmt::Display for WorkloadKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VanillaDdpm => write!(f, "vanilla_ddpm"),
            Self::ConditionalDdpm => write!(f, "conditional_ddpm"),
            Self::SegmentationUnet => write!(f, "segmentation_unet"),
            Self::Custom => write!(f, "custom"),
        }
    }
}

impl FromStr for WorkloadKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vanilla_ddpm" => Ok(Self::VanillaDdpm),
            "conditional_ddpm" => Ok(Self::ConditionalDdpm),
            "segmentation_unet" => Ok(Self::SegmentationUnet),
            "custom" => Ok(Self::Custom),
            other => Err(format!("unknown workload kind: {other}")),
        }
    }
}

/// Scientific and numerical degradation tolerances matching `schemas/workload.schema.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScientificTolerances {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_dsc_drop: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_hd95_increase: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_loss_drift_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fid_increase: Option<f64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Option<f64>>,
}

/// Command specification supporting either a shell-free command string or argv array.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum CommandSpec {
    String(String),
    Args(Vec<String>),
}

/// Benchmarkable workload specification matching `schemas/workload.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorkloadSpec {
    pub id: String,
    pub name: String,
    pub kind: WorkloadKind,
    #[serde(default)]
    pub entry_module: Option<String>,
    #[serde(default)]
    pub command: Option<CommandSpec>,
    #[serde(default)]
    pub working_dir: Option<String>,
    pub batch_size: u64,
    pub steps: u64,
    pub warmup_steps: u64,
    pub seed: u64,
    pub preserve_training_protocol: bool,
    #[serde(default)]
    pub protected_paths: Vec<String>,
    #[serde(default)]
    pub scientific_tolerances: ScientificTolerances,
    #[serde(default)]
    pub description: Option<String>,
}

/// Workload reference in a benchmark plan: either a string ID or an embedded `WorkloadSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum WorkloadRef {
    Id(String),
    Spec(Box<WorkloadSpec>),
}

/// Execution budget caps matching `schemas/plan.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetSpec {
    pub max_duration_sec: f64,
    pub max_cost_usd: f64,
    pub planned_training_hours: f64,
    pub expected_speedup_pct: f64,
}

/// Return-on-investment calculation for deciding whether benchmarking is worthwhile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoiEstimate {
    pub planned_training_hours: f64,
    pub trial_budget_hours: f64,
    pub expected_throughput_gain_pct: f64,
    pub optimized_training_hours: f64,
    pub gross_hours_saved: f64,
    pub net_hours_saved: f64,
    pub break_even_speedup_pct: f64,
    pub worthwhile: bool,
    pub rationale: String,
}

/// Benchmark execution plan matching `schemas/plan.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BenchmarkPlan {
    pub plan_id: String,
    pub workload: WorkloadRef,
    pub target_gpu: String,
    pub environment: EnvironmentKind,
    pub baseline_technique: String,
    pub candidate_techniques: Vec<String>,
    pub aa_noise_repeats: u32,
    pub interleaved: bool,
    pub gpu_authorized: bool,
    pub budget: BudgetSpec,
    pub created_at: String,
}

/// Role of an individual benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkRole {
    Baseline,
    AaNoise,
    Candidate,
    Profile,
}

/// Execution status of a benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Completed,
    InvalidThermalDrift,
    Failed,
    Cancelled,
    Running,
    Pending,
}

/// Optional profiler breakdown summary matching `schemas/benchmark.schema.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProfilerSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_time_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_kernel_time_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataloader_time_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_copy_time_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_ops: Vec<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

/// Measured timing, throughput, memory, and telemetry metrics matching `schemas/benchmark.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BenchmarkMetrics {
    pub run_id: String,
    pub plan_id: String,
    pub role: BenchmarkRole,
    pub technique: String,
    pub status: RunStatus,
    pub step_latency_median_ms: f64,
    pub step_latency_p95_ms: f64,
    pub samples_per_sec: f64,
    pub wall_clock_sec: f64,
    pub compile_time_sec: f64,
    #[serde(default)]
    pub peak_vram_allocated_mb: Option<f64>,
    #[serde(default)]
    pub peak_vram_reserved_mb: Option<f64>,
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
    pub gpu_telemetry: GpuTelemetry,
    #[serde(default)]
    pub profiler_summary: Option<ProfilerSummary>,
}

/// Validation gate identifiers (G0..G5) matching `schemas/validation.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum GateId {
    G0,
    G1,
    G2,
    G3,
    G4,
    G5,
}

impl fmt::Display for GateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::G0 => write!(f, "G0"),
            Self::G1 => write!(f, "G1"),
            Self::G2 => write!(f, "G2"),
            Self::G3 => write!(f, "G3"),
            Self::G4 => write!(f, "G4"),
            Self::G5 => write!(f, "G5"),
        }
    }
}

/// Outcome of an individual validation gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum GateStatus {
    Pass,
    Fail,
    Skipped,
    NotEvaluated,
}

/// Result of evaluating a single validation gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GateResult {
    pub gate: GateId,
    pub status: GateStatus,
    #[serde(default)]
    pub metrics: BTreeMap<String, serde_json::Value>,
    pub message: String,
}

/// Overall validation verdict matching `schemas/validation.schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValidationVerdict {
    Accepted,
    ProvisionalCandidate,
    Rejected,
}

/// Full G0..G5 validation report matching `schemas/validation.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ValidationReport {
    pub run_id: String,
    pub baseline_run_id: String,
    pub gates: Vec<GateResult>,
    pub overall_status: ValidationVerdict,
    #[serde(default)]
    pub measured_speedup: Option<f64>,
}

/// Lifecycle status of an empirical evidence record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    Validated,
    Provisional,
    Failed,
    Invalidated,
}

impl fmt::Display for EvidenceStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validated => write!(f, "validated"),
            Self::Provisional => write!(f, "provisional"),
            Self::Failed => write!(f, "failed"),
            Self::Invalidated => write!(f, "invalidated"),
        }
    }
}

impl FromStr for EvidenceStatus {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "validated" => Ok(Self::Validated),
            "provisional" => Ok(Self::Provisional),
            "failed" => Ok(Self::Failed),
            "invalidated" => Ok(Self::Invalidated),
            other => Err(format!("unknown evidence status: {other}")),
        }
    }
}

/// Content-addressed immutable empirical evidence record matching `schemas/evidence.schema.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceRecord {
    pub evidence_id: String,
    pub workload: String,
    pub gpu_architecture: String,
    pub gpu_model: String,
    pub precision: String,
    pub technique: String,
    pub status: EvidenceStatus,
    pub baseline_run_id: String,
    pub candidate_run_id: String,
    pub source_commit: String,
    pub environment_fingerprint: String,
    #[serde(default)]
    pub speedup: Option<f64>,
    #[serde(default)]
    pub quality_gate: BTreeMap<String, serde_json::Value>,
    pub content_sha256: String,
    pub created_at: String,
}

/// Side-by-side comparison of a candidate run against its baseline run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RunComparison {
    pub baseline_run_id: String,
    pub candidate_run_id: String,
    pub baseline_technique: String,
    pub candidate_technique: String,
    #[serde(default)]
    pub speedup_throughput: Option<f64>,
    #[serde(default)]
    pub speedup_latency_median: Option<f64>,
    #[serde(default)]
    pub latency_delta_pct: Option<f64>,
    #[serde(default)]
    pub vram_delta_mb: Option<f64>,
    #[serde(default)]
    pub aa_noise_cv_pct: Option<f64>,
    pub exceeds_noise_floor: bool,
    #[serde(default)]
    pub notes: Vec<String>,
}

fn default_true() -> bool {
    true
}
