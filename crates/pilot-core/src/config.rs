//! Configuration loading and saving utilities for ComputePilot V2.
//!
//! Supports policies (`policies/*.toml`), workload specifications (`schemas/workload.schema.json`),
//! benchmark plans (`schemas/plan.schema.json`), hardware profiles (`profiles/hardware/*.toml`),
//! and environment profiles (`profiles/environments/*.toml`).

use crate::types::{
    BenchmarkPlan, EnvironmentKind, EnvironmentProfile, EnvironmentSafetyConfig,
    HardwareCapabilities, HardwareProfile, WorkloadSpec,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use thiserror::Error;

/// Errors returned while loading or saving configuration artifacts.
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("I/O error reading/writing {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("TOML parse error in {path}: {source}")]
    TomlParse {
        path: String,
        #[source]
        source: toml::de::Error,
    },
    #[error("TOML serialize error for {path}: {source}")]
    TomlSerialize {
        path: String,
        #[source]
        source: toml::ser::Error,
    },
    #[error("JSON parse/serialize error in {path}: {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid configuration in {path}: {message}")]
    Validation { path: String, message: String },
    #[error("write blocked by policy for {path}: {reason}")]
    PolicyDenied { path: String, reason: String },
}

/// Execution policy enforcing default-deny GPU access, budget caps, thermal limits,
/// worker command allowlists, secret redaction, and read-only path protection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PolicyConfig {
    pub name: String,
    #[serde(default)]
    pub description: String,

    // Execution
    pub authorize_gpu: bool,
    pub allow_gpu_execution: bool,
    pub allow_remote_execution: bool,
    pub force_device: String,

    // Budget
    pub max_duration_sec: f64,
    pub max_cost_usd: f64,
    pub max_aa_noise_repeats: u32,
    pub default_aa_noise_repeats: u32,
    pub require_interleaved: bool,

    // Thermal drift
    pub max_temp_c: f64,
    pub max_clock_drop_pct: f64,
    pub invalidate_on_thermal_drift: bool,

    // Validation thresholds
    pub min_speedup_over_noise_pct: f64,
    pub min_speedup_above_aa_noise_multiplier: f64,
    pub max_aa_noise_cv_pct: f64,
    pub require_quality_gates: bool,
    pub require_clean_git_tree: bool,

    // Worker allowlist
    pub disallow_shell_injection: bool,
    pub allowed_worker_commands: Vec<String>,
    pub allowed_worker_modules: Vec<String>,
    pub allowed_env_vars: Vec<String>,

    // Secret redaction
    pub redact_secrets_in_logs: bool,
    pub redact_secrets_in_evidence: bool,
    pub redaction_replacement: String,
    pub secret_patterns: Vec<String>,

    // Read-only path protection
    pub enforce_protected_paths: bool,
    pub preserve_training_protocol: bool,
    pub block_protocol_mutations: bool,
    pub protected_paths: Vec<String>,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            description: "Default-deny GPU execution policy with standard thermal, budget, and path guards.".to_string(),
            authorize_gpu: false,
            allow_gpu_execution: true,
            allow_remote_execution: false,
            force_device: "auto".to_string(),
            max_duration_sec: 900.0,
            max_cost_usd: 2.0,
            max_aa_noise_repeats: 5,
            default_aa_noise_repeats: 2,
            require_interleaved: true,
            max_temp_c: 85.0,
            max_clock_drop_pct: 10.0,
            invalidate_on_thermal_drift: true,
            min_speedup_over_noise_pct: 5.0,
            min_speedup_above_aa_noise_multiplier: 2.0,
            max_aa_noise_cv_pct: 5.0,
            require_quality_gates: true,
            require_clean_git_tree: false,
            disallow_shell_injection: true,
            allowed_worker_commands: vec![
                "python3".to_string(),
                "python".to_string(),
                ".venv/bin/python".to_string(),
                ".venv/bin/python3".to_string(),
            ],
            allowed_worker_modules: vec![
                "computepilot_worker".to_string(),
                "computepilot_worker.__main__".to_string(),
                "computepilot_worker.profiler".to_string(),
                "computepilot_worker.benchmark".to_string(),
                "computepilot_worker.validation".to_string(),
            ],
            allowed_env_vars: vec![
                "CUDA_VISIBLE_DEVICES".to_string(),
                "PYTORCH_CUDA_ALLOC_CONF".to_string(),
                "TORCH_LOGS".to_string(),
                "OMP_NUM_THREADS".to_string(),
                "MKL_NUM_THREADS".to_string(),
                "COMPUTEPILOT_SEED".to_string(),
            ],
            redact_secrets_in_logs: true,
            redact_secrets_in_evidence: true,
            redaction_replacement: "[REDACTED]".to_string(),
            secret_patterns: vec![
                r#"(?i)(api[_-]?key|secret|token|password|passwd|auth[_-]?header)\s*[:=]\s*["']?[A-Za-z0-9._/+=-]{8,}["']?"#.to_string(),
                r"sk-[A-Za-z0-9_-]{20,}".to_string(),
                r"sk-ant-[A-Za-z0-9_-]{20,}".to_string(),
                r"ghp_[A-Za-z0-9]{36}".to_string(),
                r"github_pat_[A-Za-z0-9_]{22,}".to_string(),
                r"hf_[A-Za-z0-9]{20,}".to_string(),
                r"AKIA[0-9A-Z]{16}".to_string(),
                r"ak-[A-Za-z0-9_-]{16,}".to_string(),
                r"Bearer\s+[A-Za-z0-9._-]{16,}".to_string(),
            ],
            enforce_protected_paths: true,
            preserve_training_protocol: true,
            block_protocol_mutations: true,
            protected_paths: vec![
                "eval/**".to_string(),
                "datasets/**".to_string(),
                "data/**".to_string(),
                "checkpoints/**".to_string(),
                "policies/**".to_string(),
                "schemas/**".to_string(),
                "*.pt".to_string(),
                "*.pth".to_string(),
                "*.safetensors".to_string(),
            ],
        }
    }
}

/// Raw nested TOML schema matching `policies/*.toml`.
#[derive(Debug, Deserialize)]
struct PolicyFileToml {
    name: Option<String>,
    description: Option<String>,
    execution: Option<PolicyExecutionToml>,
    budget: Option<PolicyBudgetToml>,
    thermal_drift: Option<PolicyThermalToml>,
    validation: Option<PolicyValidationToml>,
    worker_allowlist: Option<PolicyWorkerAllowlistToml>,
    redaction: Option<PolicyRedactionToml>,
    read_only_protection: Option<PolicyReadOnlyToml>,
}

#[derive(Debug, Deserialize)]
struct PolicyExecutionToml {
    authorize_gpu: Option<bool>,
    allow_gpu_execution: Option<bool>,
    allow_remote_execution: Option<bool>,
    force_device: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PolicyBudgetToml {
    max_duration_sec: Option<f64>,
    max_cost_usd: Option<f64>,
    max_aa_noise_repeats: Option<u32>,
    default_aa_noise_repeats: Option<u32>,
    require_interleaved: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PolicyThermalToml {
    max_sm_clock_drop_pct: Option<f64>,
    max_temperature_c: Option<f64>,
    invalidate_on_thermal_drift: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PolicyValidationToml {
    min_speedup_pct: Option<f64>,
    min_speedup_above_aa_noise_multiplier: Option<f64>,
    max_aa_noise_cv_pct: Option<f64>,
    require_quality_gates: Option<bool>,
    require_clean_git_tree: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct PolicyWorkerAllowlistToml {
    disallow_shell_injection: Option<bool>,
    allowed_python_executables: Option<Vec<String>>,
    allowed_worker_modules: Option<Vec<String>>,
    allowed_env_vars: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct PolicyRedactionToml {
    redact_secrets_in_logs: Option<bool>,
    redact_secrets_in_evidence: Option<bool>,
    replacement: Option<String>,
    patterns: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct PolicyReadOnlyToml {
    enforce_protected_paths: Option<bool>,
    preserve_training_protocol: Option<bool>,
    block_protocol_mutations: Option<bool>,
    protected_paths: Option<Vec<String>>,
}

impl From<PolicyFileToml> for PolicyConfig {
    fn from(raw: PolicyFileToml) -> Self {
        let mut cfg = PolicyConfig::default();
        if let Some(name) = raw.name {
            cfg.name = name;
        }
        if let Some(desc) = raw.description {
            cfg.description = desc;
        }
        if let Some(exec) = raw.execution {
            if let Some(v) = exec.authorize_gpu {
                cfg.authorize_gpu = v;
            }
            if let Some(v) = exec.allow_gpu_execution {
                cfg.allow_gpu_execution = v;
            }
            if let Some(v) = exec.allow_remote_execution {
                cfg.allow_remote_execution = v;
            }
            if let Some(v) = exec.force_device {
                cfg.force_device = v;
            }
        }
        if let Some(budget) = raw.budget {
            if let Some(v) = budget.max_duration_sec {
                cfg.max_duration_sec = v;
            }
            if let Some(v) = budget.max_cost_usd {
                cfg.max_cost_usd = v;
            }
            if let Some(v) = budget.max_aa_noise_repeats {
                cfg.max_aa_noise_repeats = v;
            }
            if let Some(v) = budget.default_aa_noise_repeats {
                cfg.default_aa_noise_repeats = v;
            }
            if let Some(v) = budget.require_interleaved {
                cfg.require_interleaved = v;
            }
        }
        if let Some(thermal) = raw.thermal_drift {
            if let Some(v) = thermal.max_temperature_c {
                cfg.max_temp_c = v;
            }
            if let Some(v) = thermal.max_sm_clock_drop_pct {
                cfg.max_clock_drop_pct = v;
            }
            if let Some(v) = thermal.invalidate_on_thermal_drift {
                cfg.invalidate_on_thermal_drift = v;
            }
        }
        if let Some(val) = raw.validation {
            if let Some(v) = val.min_speedup_pct {
                cfg.min_speedup_over_noise_pct = v;
            }
            if let Some(v) = val.min_speedup_above_aa_noise_multiplier {
                cfg.min_speedup_above_aa_noise_multiplier = v;
            }
            if let Some(v) = val.max_aa_noise_cv_pct {
                cfg.max_aa_noise_cv_pct = v;
            }
            if let Some(v) = val.require_quality_gates {
                cfg.require_quality_gates = v;
            }
            if let Some(v) = val.require_clean_git_tree {
                cfg.require_clean_git_tree = v;
            }
        }
        if let Some(wl) = raw.worker_allowlist {
            if let Some(v) = wl.disallow_shell_injection {
                cfg.disallow_shell_injection = v;
            }
            if let Some(v) = wl.allowed_python_executables {
                cfg.allowed_worker_commands = v;
            }
            if let Some(v) = wl.allowed_worker_modules {
                cfg.allowed_worker_modules = v;
            }
            if let Some(v) = wl.allowed_env_vars {
                cfg.allowed_env_vars = v;
            }
        }
        if let Some(red) = raw.redaction {
            if let Some(v) = red.redact_secrets_in_logs {
                cfg.redact_secrets_in_logs = v;
            }
            if let Some(v) = red.redact_secrets_in_evidence {
                cfg.redact_secrets_in_evidence = v;
            }
            if let Some(v) = red.replacement {
                cfg.redaction_replacement = v;
            }
            if let Some(v) = red.patterns {
                cfg.secret_patterns = v;
            }
        }
        if let Some(ro) = raw.read_only_protection {
            if let Some(v) = ro.enforce_protected_paths {
                cfg.enforce_protected_paths = v;
            }
            if let Some(v) = ro.preserve_training_protocol {
                cfg.preserve_training_protocol = v;
            }
            if let Some(v) = ro.block_protocol_mutations {
                cfg.block_protocol_mutations = v;
            }
            if let Some(v) = ro.protected_paths {
                cfg.protected_paths = v;
            }
        }
        cfg
    }
}

/// Raw TOML representation of `profiles/hardware/*.toml`.
#[derive(Debug, Deserialize)]
struct HardwareProfileToml {
    architecture: String,
    display_name: String,
    min_compute_capability: String,
    max_compute_capability: String,
    #[serde(default)]
    typical_gpus: Vec<String>,
    #[serde(default)]
    supported_precisions: Vec<String>,
    #[serde(default)]
    flash_attention_2: bool,
    #[serde(default = "default_true")]
    torch_compile: bool,
    #[serde(default = "default_thermal_warn")]
    thermal_throttle_warning_c: u32,
    #[serde(default = "default_true")]
    runtime_evidence_overrides: bool,
    #[serde(default)]
    notes: String,
}

fn default_true() -> bool {
    true
}

fn default_thermal_warn() -> u32 {
    83
}

/// Derives `HardwareCapabilities` booleans from a `HardwareProfile`'s fields.
pub fn derive_capabilities(profile: &HardwareProfile) -> HardwareCapabilities {
    let has = |p: &str| {
        profile
            .supported_precisions
            .iter()
            .any(|item| item.eq_ignore_ascii_case(p))
    };
    let fp16 = has("fp16");
    let bf16 = has("bf16");
    let tf32 = has("tf32");
    let tensor_cores = fp16 || bf16 || tf32;
    HardwareCapabilities {
        supported_precisions: profile.supported_precisions.clone(),
        fp16,
        bf16,
        tf32,
        flash_attention_2: profile.flash_attention_2,
        torch_compile: profile.torch_compile,
        tensor_cores,
    }
}

impl From<HardwareProfileToml> for HardwareProfile {
    fn from(raw: HardwareProfileToml) -> Self {
        let mut profile = HardwareProfile {
            architecture: raw.architecture,
            display_name: raw.display_name,
            gpu_model: None,
            compute_capability: None,
            vram_mb: None,
            min_compute_capability: raw.min_compute_capability,
            max_compute_capability: raw.max_compute_capability,
            typical_gpus: raw.typical_gpus,
            supported_precisions: raw.supported_precisions,
            flash_attention_2: raw.flash_attention_2,
            torch_compile: raw.torch_compile,
            thermal_throttle_warning_c: raw.thermal_throttle_warning_c,
            runtime_evidence_overrides: raw.runtime_evidence_overrides,
            notes: raw.notes,
            capabilities: HardwareCapabilities::default(),
        };
        profile.capabilities = derive_capabilities(&profile);
        profile
    }
}

/// Loads a [`PolicyConfig`] from `path` (TOML or JSON), or returns [`PolicyConfig::default()`] if `None`.
pub fn load_policy(path: Option<&Path>) -> Result<PolicyConfig, ConfigError> {
    let Some(path) = path else {
        return Ok(PolicyConfig::default());
    };
    let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let path_str = path.display().to_string();

    if path.extension().and_then(|e| e.to_str()) == Some("json") {
        return serde_json::from_str::<PolicyConfig>(&content).map_err(|source| {
            ConfigError::Json {
                path: path_str,
                source,
            }
        });
    }

    // Try flat PolicyConfig first if it contains `authorize_gpu` at top-level, otherwise nested `policies/*.toml`.
    if let Ok(flat) = toml::from_str::<PolicyConfig>(&content) {
        return Ok(flat);
    }

    let nested: PolicyFileToml =
        toml::from_str(&content).map_err(|source| ConfigError::TomlParse {
            path: path_str,
            source,
        })?;
    Ok(PolicyConfig::from(nested))
}

/// Loads a [`WorkloadSpec`] from a JSON or TOML file.
pub fn load_workload(path: &Path) -> Result<WorkloadSpec, ConfigError> {
    let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let path_str = path.display().to_string();
    let spec: WorkloadSpec = if path.extension().and_then(|e| e.to_str()) == Some("toml") {
        toml::from_str(&content).map_err(|source| ConfigError::TomlParse {
            path: path_str.clone(),
            source,
        })?
    } else {
        serde_json::from_str(&content).map_err(|source| ConfigError::Json {
            path: path_str.clone(),
            source,
        })?
    };

    if spec.entry_module.is_none() && spec.command.is_none() {
        return Err(ConfigError::Validation {
            path: path_str,
            message: "workload must specify either `entry_module` or `command`".to_string(),
        });
    }
    if spec.batch_size == 0 || spec.steps == 0 {
        return Err(ConfigError::Validation {
            path: path_str,
            message: "`batch_size` and `steps` must be >= 1".to_string(),
        });
    }
    Ok(spec)
}

/// Loads a [`BenchmarkPlan`] from a JSON or TOML file.
pub fn load_plan(path: &Path) -> Result<BenchmarkPlan, ConfigError> {
    let content = fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let path_str = path.display().to_string();
    if path.extension().and_then(|e| e.to_str()) == Some("toml") {
        toml::from_str(&content).map_err(|source| ConfigError::TomlParse {
            path: path_str,
            source,
        })
    } else {
        serde_json::from_str(&content).map_err(|source| ConfigError::Json {
            path: path_str,
            source,
        })
    }
}

/// Saves a [`BenchmarkPlan`] to `path` after verifying [`crate::PolicyEngine::check_path_writable`]
/// against [`PolicyConfig::default`].
pub fn save_plan(plan: &BenchmarkPlan, path: &Path) -> Result<(), ConfigError> {
    save_plan_with_policy(plan, path, &PolicyConfig::default())
}

/// Saves a [`BenchmarkPlan`] to `path` after verifying `path` is writable under `policy`.
pub fn save_plan_with_policy(
    plan: &BenchmarkPlan,
    path: &Path,
    policy: &PolicyConfig,
) -> Result<(), ConfigError> {
    let decision = crate::policy::PolicyEngine::check_path_writable(path, policy);
    if !decision.is_allowed() {
        return Err(ConfigError::PolicyDenied {
            path: path.display().to_string(),
            reason: decision.reasons.join("; "),
        });
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ConfigError::Io {
            path: parent.display().to_string(),
            source,
        })?;
    }
    let path_str = path.display().to_string();
    let serialized = if path.extension().and_then(|e| e.to_str()) == Some("toml") {
        toml::to_string_pretty(plan).map_err(|source| ConfigError::TomlSerialize {
            path: path_str.clone(),
            source,
        })?
    } else {
        serde_json::to_string_pretty(plan).map_err(|source| ConfigError::Json {
            path: path_str.clone(),
            source,
        })?
    };
    fs::write(path, serialized).map_err(|source| ConfigError::Io {
        path: path_str,
        source,
    })
}

/// Returns built-in default hardware profiles (Turing, Ampere, Ada, Hopper, CPU).
pub fn default_hardware_profiles() -> Vec<HardwareProfile> {
    let specs = [
        (
            "turing",
            "NVIDIA Turing (SM 7.5)",
            "7.5",
            "7.5",
            vec![
                "Tesla T4",
                "RTX 2060",
                "RTX 2070",
                "RTX 2080",
                "RTX 2080 Ti",
                "Quadro RTX 6000",
            ],
            vec!["fp32", "fp16"],
            false,
            true,
            82,
            "Turing lacks native BF16/TF32 tensor cores and FlashAttention-2 support; use FP16 AMP.",
        ),
        (
            "ampere",
            "NVIDIA Ampere (SM 8.0 - 8.7)",
            "8.0",
            "8.7",
            vec![
                "RTX 3050", "RTX 3060", "RTX 3080", "RTX 3090", "A10", "A40", "A100",
            ],
            vec!["fp32", "fp16", "bf16", "tf32"],
            true,
            true,
            83,
            "Ampere provides native BF16 and TF32 tensor cores and FlashAttention-2 support.",
        ),
        (
            "ada",
            "NVIDIA Ada Lovelace (SM 8.9)",
            "8.9",
            "8.9",
            vec![
                "L4", "L40", "L40S", "RTX 4060", "RTX 4070", "RTX 4080", "RTX 4090",
            ],
            vec!["fp32", "fp16", "bf16", "tf32"],
            true,
            true,
            83,
            "Ada Lovelace provides FP16/BF16/TF32 tensor cores, large L2 cache, and FlashAttention-2.",
        ),
        (
            "hopper",
            "NVIDIA Hopper (SM 9.0)",
            "9.0",
            "9.0",
            vec!["H100", "H100 SXM", "H100 PCIe", "H200"],
            vec!["fp32", "fp16", "bf16", "tf32"],
            true,
            true,
            83,
            "Hopper supports FP16, BF16, TF32, FlashAttention-2/3, and Transformer Engine.",
        ),
    ];

    let mut out: Vec<HardwareProfile> = specs
        .into_iter()
        .map(
            |(arch, display, min_cc, max_cc, gpus, precisions, fa2, compile, therm, notes)| {
                let mut p = HardwareProfile {
                    architecture: arch.to_string(),
                    display_name: display.to_string(),
                    gpu_model: None,
                    compute_capability: None,
                    vram_mb: None,
                    min_compute_capability: min_cc.to_string(),
                    max_compute_capability: max_cc.to_string(),
                    typical_gpus: gpus.into_iter().map(str::to_string).collect(),
                    supported_precisions: precisions.into_iter().map(str::to_string).collect(),
                    flash_attention_2: fa2,
                    torch_compile: compile,
                    thermal_throttle_warning_c: therm,
                    runtime_evidence_overrides: true,
                    notes: notes.to_string(),
                    capabilities: HardwareCapabilities::default(),
                };
                p.capabilities = derive_capabilities(&p);
                p
            },
        )
        .collect();
    out.push(HardwareProfile::default());
    out
}

/// Loads all `*.toml` hardware profiles from `dir`, or returns built-in defaults if `dir` is `None` or missing.
pub fn load_hardware_profiles(dir: Option<&Path>) -> Result<Vec<HardwareProfile>, ConfigError> {
    let Some(dir) = dir else {
        return Ok(default_hardware_profiles());
    };
    if !dir.exists() {
        return Ok(default_hardware_profiles());
    }
    let mut profiles = Vec::new();
    let entries = fs::read_dir(dir).map_err(|source| ConfigError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ConfigError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let content = fs::read_to_string(&path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let raw: HardwareProfileToml =
            toml::from_str(&content).map_err(|source| ConfigError::TomlParse {
                path: path.display().to_string(),
                source,
            })?;
        profiles.push(HardwareProfile::from(raw));
    }
    if profiles.is_empty() {
        return Ok(default_hardware_profiles());
    }
    profiles.sort_by(|a, b| a.architecture.cmp(&b.architecture));
    Ok(profiles)
}

/// Returns built-in default environment profiles (local, wsl, colab, kaggle, modal).
pub fn default_environment_profiles() -> Vec<EnvironmentProfile> {
    vec![
        EnvironmentProfile {
            environment: EnvironmentKind::Local,
            display_name: "Local Workstation / Server".to_string(),
            execution_mode: "live_local".to_string(),
            default_timeout_sec: 900,
            gpu_authorized_default: false,
            billing_model: "free_local".to_string(),
            safety: EnvironmentSafetyConfig::default(),
            notes: Some("Direct local execution; GPU requires explicit authorization.".to_string()),
        },
        EnvironmentProfile {
            environment: EnvironmentKind::Wsl,
            display_name: "WSL2 (Windows Host GPU Passthrough)".to_string(),
            execution_mode: "live_local".to_string(),
            default_timeout_sec: 900,
            gpu_authorized_default: false,
            billing_model: "free_local".to_string(),
            safety: EnvironmentSafetyConfig::default(),
            notes: Some("WSL2 WDDM GPU passthrough; avoid /mnt/* dataset I/O.".to_string()),
        },
        EnvironmentProfile {
            environment: EnvironmentKind::Colab,
            display_name: "Google Colab Notebook Bundle".to_string(),
            execution_mode: "export_import_bundle".to_string(),
            default_timeout_sec: 1800,
            gpu_authorized_default: false,
            billing_model: "free_quota".to_string(),
            safety: EnvironmentSafetyConfig::default(),
            notes: Some("Export/import bundle workflow for Colab.".to_string()),
        },
        EnvironmentProfile {
            environment: EnvironmentKind::Kaggle,
            display_name: "Kaggle Notebook Bundle".to_string(),
            execution_mode: "export_import_bundle".to_string(),
            default_timeout_sec: 1800,
            gpu_authorized_default: false,
            billing_model: "free_quota".to_string(),
            safety: EnvironmentSafetyConfig::default(),
            notes: Some("Export/import bundle workflow for Kaggle.".to_string()),
        },
        EnvironmentProfile {
            environment: EnvironmentKind::Modal,
            display_name: "Modal Serverless GPU".to_string(),
            execution_mode: "opt_in_remote".to_string(),
            default_timeout_sec: 1200,
            gpu_authorized_default: false,
            billing_model: "per_second_paid".to_string(),
            safety: EnvironmentSafetyConfig {
                require_explicit_gpu_auth: true,
                allow_remote_execution: false,
                max_budget_usd: 5.0,
                read_only_protected_paths: true,
                protect_credentials: true,
                notes: None,
                extra: Default::default(),
            },
            notes: Some("Paid remote execution disabled by default.".to_string()),
        },
    ]
}

/// Loads all `*.toml` environment profiles from `dir`, or returns defaults if `dir` is `None` or missing.
pub fn load_environment_profiles(
    dir: Option<&Path>,
) -> Result<Vec<EnvironmentProfile>, ConfigError> {
    let Some(dir) = dir else {
        return Ok(default_environment_profiles());
    };
    if !dir.exists() {
        return Ok(default_environment_profiles());
    }
    let mut profiles = Vec::new();
    let entries = fs::read_dir(dir).map_err(|source| ConfigError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ConfigError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let content = fs::read_to_string(&path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let mut prof: EnvironmentProfile =
            toml::from_str(&content).map_err(|source| ConfigError::TomlParse {
                path: path.display().to_string(),
                source,
            })?;
        if prof.notes.is_none() {
            prof.notes = prof.safety.notes.clone();
        }
        profiles.push(prof);
    }
    if profiles.is_empty() {
        return Ok(default_environment_profiles());
    }
    profiles.sort_by_key(|a| a.environment.to_string());
    Ok(profiles)
}
