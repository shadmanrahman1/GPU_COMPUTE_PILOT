//! CLI argument parser and command handlers with 1:1 parity with `pilot-mcp`.

use anyhow::{Context, Result, bail};
use chrono::Utc;
use clap::{Args, Parser, Subcommand, ValueEnum};
use pilot_benchmark::{
    AaNoiseResult, BenchmarkController, compare_runs_with_policy, detect_git_commit,
    plan_benchmark_with_roi, render_json_report, render_markdown_report,
};
use pilot_core::{
    BenchmarkMetrics, BenchmarkPlan, BenchmarkRole, BudgetSpec, EnvironmentKind, EvidenceRecord,
    EvidenceStatus, PolicyConfig, PolicyDecision, PolicyEngine, ProfilerSummary, RunStatus,
    WorkloadRef, inspect_project, load_plan, load_policy, load_workload, recommend_optimizations,
    save_plan,
};
use pilot_hardware::{detect_environment, resolve_hardware_profile};
use pilot_knowledge::{KnowledgeStore, canonical_json_string, compute_evidence_sha256};
use pilot_mcp::{McpServerState, serve_stdio};
use pilot_runner::{PythonDiscovery, RunRegistry, SubprocessRunner};
use pilot_validation::ValidationController;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};
use tracing::info;

#[derive(Debug, Parser)]
#[command(
    name = "computepilot",
    version,
    about = "ComputePilot V2: safe, empirical GPU optimization, benchmarking, and scientific validation"
)]
pub struct Cli {
    /// Emit machine-readable JSON output on stdout.
    #[arg(long, global = true)]
    pub json: bool,

    /// Path to SQLite empirical knowledge store.
    #[arg(long, global = true, default_value = ".computepilot/knowledge.sqlite")]
    pub db: PathBuf,

    /// Path to policy TOML/JSON file (defaults to `policies/default.toml` or built-in default).
    #[arg(long, global = true)]
    pub policy: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Verify Rust binary, Python worker, PyTorch/CUDA, NVML, SQLite store, and repo assets.
    Doctor,

    /// Render or write agent MCP configuration for Codex, Antigravity, OpenCode, or Claude Code.
    Setup(SetupArgs),

    /// Probe live hardware, OS, CUDA/PyTorch versions, and matching hardware profile.
    Detect(DetectArgs),

    /// Perform a strictly read-only static Python AST audit of a target directory.
    Inspect(InspectArgs),

    /// Recommend hardware-supported Tier 1/2/3 optimizations with explicit exclusions.
    Recommend(RecommendArgs),

    /// Freeze workload specification, evaluate ROI & budget caps, and output a BenchmarkPlan.
    Plan(PlanArgs),

    /// Execute baseline, A/A noise, candidate, profiler, or full benchmark sequence.
    Benchmark(BenchmarkArgs),

    /// Run G0-G5 numerical and scientific validation gates and persist to SQLite.
    Validate(ValidateArgs),

    /// Compare stored baseline vs candidate runs from SQLite.
    Compare(CompareArgs),

    /// Generate an evidence-based Markdown or JSON optimization report from stored runs.
    Report(ReportArgs),

    /// Search, record, list, or invalidate empirical knowledge records in SQLite.
    Knowledge(KnowledgeArgs),

    /// Export a self-contained reproducible bundle for Colab, Kaggle, or Modal (no live cloud calls).
    Export(ExportArgs),

    /// Verify SHA-256 integrity and import an external Colab/Kaggle `evidence.json` receipt.
    Import(ImportArgs),

    /// Start the official RMCP stdio MCP server (logs strictly on stderr).
    Mcp,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SetupAgent {
    Codex,
    Antigravity,
    Opencode,
    ClaudeCode,
}

impl SetupAgent {
    fn as_str(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Antigravity => "antigravity",
            Self::Opencode => "opencode",
            Self::ClaudeCode => "claude-code",
        }
    }
}

#[derive(Debug, Args)]
pub struct SetupArgs {
    /// Target agent client.
    #[arg(long, value_enum)]
    pub agent: SetupAgent,

    /// Optional destination file to write configuration to (never clobbers home config without --output).
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Print configuration without writing files even when `--output` is supplied.
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Debug, Args)]
pub struct DetectArgs {
    /// Optional target GPU/architecture query (e.g., T4, L4, ampere, cpu).
    #[arg(long)]
    pub target: Option<String>,
}

#[derive(Debug, Args)]
pub struct InspectArgs {
    /// Target directory or Python file to inspect read-only.
    pub path: PathBuf,
}

#[derive(Debug, Args)]
pub struct RecommendArgs {
    /// Target GPU/architecture or `auto` for live detection.
    #[arg(long, default_value = "auto")]
    pub target: String,

    /// Optional project path for AST-guided recommendations.
    #[arg(long)]
    pub project: Option<PathBuf>,

    /// Optional workload kind (vanilla_ddpm, conditional_ddpm, segmentation_unet, custom).
    #[arg(long)]
    pub workload: Option<String>,

    /// Allow recommendations that alter the scientific training protocol.
    #[arg(long)]
    pub no_preserve_protocol: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum EnvironmentArg {
    Local,
    Wsl,
    Colab,
    Kaggle,
    Modal,
}

impl From<EnvironmentArg> for EnvironmentKind {
    fn from(value: EnvironmentArg) -> Self {
        match value {
            EnvironmentArg::Local => Self::Local,
            EnvironmentArg::Wsl => Self::Wsl,
            EnvironmentArg::Colab => Self::Colab,
            EnvironmentArg::Kaggle => Self::Kaggle,
            EnvironmentArg::Modal => Self::Modal,
        }
    }
}

#[derive(Debug, Args)]
pub struct PlanArgs {
    /// Path to workload TOML/JSON file.
    #[arg(long)]
    pub workload: PathBuf,

    /// Target GPU/architecture or `cpu` / `auto`.
    #[arg(long, default_value = "cpu")]
    pub target: String,

    /// Target execution environment.
    #[arg(long, value_enum, default_value_t = EnvironmentArg::Local)]
    pub environment: EnvironmentArg,

    /// Comma-separated candidate techniques (e.g., `channels_last,dataloader_prefetch`).
    #[arg(long)]
    pub techniques: Option<String>,

    /// Explicit opt-in to authorize GPU execution (default-deny: false).
    #[arg(long)]
    pub authorize_gpu: bool,

    /// Maximum allowed execution duration in seconds.
    #[arg(long)]
    pub max_duration_sec: Option<f64>,

    /// Maximum allowed cloud/compute spend in USD.
    #[arg(long)]
    pub max_cost_usd: Option<f64>,

    /// Planned total training hours for ROI modeling.
    #[arg(long)]
    pub planned_training_hours: Option<f64>,

    /// Expected speedup percentage for ROI modeling.
    #[arg(long)]
    pub expected_speedup_pct: Option<f64>,

    /// Optional output path to save the frozen BenchmarkPlan JSON/TOML.
    #[arg(long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct BenchmarkArgs {
    /// Path to frozen BenchmarkPlan JSON/TOML file.
    #[arg(long)]
    pub plan: PathBuf,

    /// Benchmark execution mode: baseline, aa_noise, candidate, profile, or full.
    #[arg(long, default_value = "baseline")]
    pub mode: String,

    /// Candidate or profile technique name.
    #[arg(long)]
    pub technique: Option<String>,

    /// Explicit GPU authorization opt-in.
    #[arg(long)]
    pub authorize_gpu: bool,

    /// Override budget duration cap in minutes.
    #[arg(long)]
    pub budget_minutes: Option<f64>,

    /// Override A/A noise repeat count.
    #[arg(long)]
    pub repeats: Option<u32>,

    /// Optional A/A noise CV (%) from an earlier `aa_noise` run.
    #[arg(long)]
    pub aa_noise_cv_pct: Option<f64>,
}

#[derive(Debug, Args)]
pub struct ValidateArgs {
    /// Candidate run ID to validate.
    #[arg(long)]
    pub run: String,

    /// Baseline run ID (auto-resolved from same plan_id in SQLite if omitted).
    #[arg(long)]
    pub baseline: Option<String>,

    /// Path to frozen BenchmarkPlan JSON/TOML (auto-resolved from local plan cache if omitted).
    #[arg(long)]
    pub plan: Option<PathBuf>,

    /// Candidate technique override.
    #[arg(long)]
    pub technique: Option<String>,

    /// Short-horizon convergence steps for G3 (default: 5).
    #[arg(long)]
    pub g3_steps: Option<u64>,

    /// Optional A/A noise CV (%) for G5 evaluation.
    #[arg(long)]
    pub aa_noise_cv_pct: Option<f64>,
}

#[derive(Debug, Args)]
pub struct CompareArgs {
    /// Baseline run ID.
    pub baseline_id: String,

    /// Candidate run ID.
    pub candidate_id: String,

    /// Optional A/A noise CV (%) override.
    #[arg(long)]
    pub aa_noise_cv_pct: Option<f64>,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ReportFormat {
    Markdown,
    Json,
}

#[derive(Debug, Args)]
pub struct ReportArgs {
    /// Candidate run ID.
    #[arg(long)]
    pub run: String,

    /// Baseline run ID (auto-resolved from validation or same plan_id if omitted).
    #[arg(long)]
    pub baseline: Option<String>,

    /// Report output format.
    #[arg(long, value_enum, default_value_t = ReportFormat::Markdown)]
    pub format: ReportFormat,

    /// Optional output file path.
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Optional A/A noise CV (%) override.
    #[arg(long)]
    pub aa_noise_cv_pct: Option<f64>,
}

#[derive(Debug, Args)]
pub struct KnowledgeArgs {
    #[command(subcommand)]
    pub action: KnowledgeAction,
}

#[derive(Debug, Subcommand)]
pub enum KnowledgeAction {
    /// Search stored empirical evidence using SQLite FTS5 and metadata filters.
    Search {
        /// Optional full-text query string.
        query: Option<String>,
        /// Filter by GPU architecture (e.g., turing, ampere, ada, cpu).
        #[arg(long)]
        gpu_architecture: Option<String>,
        /// Filter by workload ID.
        #[arg(long)]
        workload: Option<String>,
        /// Filter by status (validated, provisional, failed, invalidated).
        #[arg(long)]
        status: Option<String>,
        /// Maximum records to return.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Record an immutable SHA-256 signed evidence entry in SQLite.
    Record {
        #[arg(long)]
        workload: String,
        #[arg(long)]
        gpu_architecture: String,
        #[arg(long)]
        gpu_model: String,
        #[arg(long)]
        precision: String,
        #[arg(long)]
        technique: String,
        #[arg(long)]
        status: String,
        #[arg(long)]
        baseline_run: String,
        #[arg(long)]
        candidate_run: String,
        #[arg(long)]
        evidence_id: Option<String>,
        #[arg(long)]
        speedup: Option<f64>,
        #[arg(long)]
        source_commit: Option<String>,
        #[arg(long)]
        fingerprint: Option<String>,
        #[arg(long)]
        notes: Option<String>,
    },
    /// List stored runs and empirical evidence entries.
    List {
        #[arg(long)]
        plan_id: Option<String>,
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Invalidate stale evidence records whose environment fingerprint drifted.
    Invalidate {
        #[arg(long)]
        workload: Option<String>,
        #[arg(long)]
        fingerprint: Option<String>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExportTarget {
    Colab,
    Kaggle,
    Modal,
}

impl ExportTarget {
    fn as_str(self) -> &'static str {
        match self {
            Self::Colab => "colab",
            Self::Kaggle => "kaggle",
            Self::Modal => "modal",
        }
    }
}

#[derive(Debug, Args)]
pub struct ExportArgs {
    /// Target export platform.
    #[arg(long, value_enum)]
    pub target: ExportTarget,

    /// Path to frozen BenchmarkPlan JSON/TOML.
    #[arg(long)]
    pub plan: PathBuf,

    /// Output directory for exported bundle files.
    #[arg(long)]
    pub out: PathBuf,

    /// Modal GPU SKU (used only when `--target modal`).
    #[arg(long, default_value = "T4")]
    pub gpu_type: String,

    /// Modal timeout in seconds (used only when `--target modal`).
    #[arg(long)]
    pub timeout_sec: Option<f64>,

    /// Modal max cost USD cap (used only when `--target modal`).
    #[arg(long)]
    pub max_cost_usd: Option<f64>,
}

#[derive(Debug, Args)]
pub struct ImportArgs {
    /// Path to signed `evidence.json` receipt exported from Colab/Kaggle or local run.
    #[arg(long)]
    pub evidence: PathBuf,

    /// Optional notes stored alongside the evidence record.
    #[arg(long)]
    pub notes: Option<String>,
}

struct RuntimeCtx {
    repo_root: PathBuf,
    db_path: PathBuf,
    policy: PolicyConfig,
    policy_path: Option<PathBuf>,
    json: bool,
}

impl RuntimeCtx {
    fn profiles_dir(&self) -> Option<PathBuf> {
        let p = self.repo_root.join("profiles");
        p.is_dir().then_some(p)
    }

    fn hardware_profiles_dir(&self) -> Option<PathBuf> {
        let p = self.repo_root.join("profiles").join("hardware");
        p.is_dir().then_some(p)
    }

    fn make_runner(&self) -> SubprocessRunner {
        let discovery = PythonDiscovery::discover(&self.repo_root);
        let timeout_sec =
            if self.policy.max_duration_sec.is_finite() && self.policy.max_duration_sec > 0.0 {
                self.policy.max_duration_sec
            } else {
                300.0
            };
        SubprocessRunner::with_registry(
            discovery,
            RunRegistry::new(),
            Duration::from_secs_f64(timeout_sec),
        )
    }

    fn plan_cache_path(&self, plan_id: &str) -> Option<PathBuf> {
        let parent = self.db_path.parent()?;
        if parent.as_os_str().is_empty() {
            Some(PathBuf::from("plans").join(format!("{plan_id}.json")))
        } else {
            Some(parent.join("plans").join(format!("{plan_id}.json")))
        }
    }

    fn cache_plan(&self, plan: &BenchmarkPlan) {
        if let Some(cache_path) = self.plan_cache_path(&plan.plan_id)
            && PolicyEngine::check_path_writable(&cache_path, &self.policy).is_allowed()
        {
            let _ = save_plan(plan, &cache_path);
        }
    }
}

pub async fn run_cli(cli: Cli) -> Result<()> {
    let cwd = std::env::current_dir().context("failed to determine working directory")?;
    let repo_root = discover_repo_root(&cwd);

    let effective_policy_path = cli
        .policy
        .clone()
        .or_else(|| std::env::var_os("COMPUTEPILOT_POLICY").map(PathBuf::from))
        .or_else(|| {
            let candidate = repo_root.join("policies").join("default.toml");
            candidate.is_file().then_some(candidate)
        });

    let policy = load_policy(effective_policy_path.as_deref())
        .context("failed to load policy configuration")?;

    let ctx = RuntimeCtx {
        repo_root,
        db_path: cli.db,
        policy,
        policy_path: effective_policy_path,
        json: cli.json,
    };

    match cli.command {
        Commands::Doctor => cmd_doctor(&ctx).await,
        Commands::Setup(args) => cmd_setup(&ctx, args),
        Commands::Detect(args) => cmd_detect(&ctx, args),
        Commands::Inspect(args) => cmd_inspect(&ctx, args),
        Commands::Recommend(args) => cmd_recommend(&ctx, args),
        Commands::Plan(args) => cmd_plan(&ctx, args),
        Commands::Benchmark(args) => cmd_benchmark(&ctx, args).await,
        Commands::Validate(args) => cmd_validate(&ctx, args).await,
        Commands::Compare(args) => cmd_compare(&ctx, args),
        Commands::Report(args) => cmd_report(&ctx, args),
        Commands::Knowledge(args) => cmd_knowledge(&ctx, args),
        Commands::Export(args) => cmd_export(&ctx, args),
        Commands::Import(args) => cmd_import(&ctx, args),
        Commands::Mcp => {
            info!("launching RMCP stdio server via `computepilot mcp`");
            let state = McpServerState::new(&ctx.repo_root, &ctx.db_path, ctx.policy.clone())?;
            serve_stdio(state).await
        }
    }
}

fn discover_repo_root(cwd: &Path) -> PathBuf {
    let from_cwd = McpServerState::discover_repo_root(cwd);
    if from_cwd.join("python").join("computepilot_worker").is_dir() {
        return from_cwd;
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        let from_exe = McpServerState::discover_repo_root(parent);
        if from_exe.join("python").join("computepilot_worker").is_dir() {
            return from_exe;
        }
    }
    cwd.to_path_buf()
}

async fn cmd_doctor(ctx: &RuntimeCtx) -> Result<()> {
    let discovery = PythonDiscovery::discover(&ctx.repo_root);
    let runner = ctx.make_runner();
    let probe = runner.probe().await;
    let env_snap = detect_environment(ctx.profiles_dir().as_deref());
    let store_res = KnowledgeStore::open(&ctx.db_path);
    let (store_ok, run_count, evidence_count, store_err) = match store_res {
        Ok(store) => {
            let runs = store.list_runs(None, 1000).map(|v| v.len()).unwrap_or(0);
            let evs = store
                .search_knowledge(None, None, None, None, 1000)
                .map(|v| v.len())
                .unwrap_or(0);
            (true, runs, evs, None)
        }
        Err(e) => (false, 0, 0, Some(e.to_string())),
    };

    let nvidia_smi_available = Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .is_ok_and(|o| o.status.success());

    let skills_present = ctx
        .repo_root
        .join("skills")
        .join("compute-pilot")
        .join("SKILL.md")
        .is_file();
    let profiles_present = ctx.repo_root.join("profiles").join("hardware").is_dir()
        && ctx.repo_root.join("profiles").join("environments").is_dir();
    let policies_present = ctx
        .repo_root
        .join("policies")
        .join("default.toml")
        .is_file();

    #[derive(Serialize)]
    struct DoctorOutput {
        binary_version: &'static str,
        repo_root: String,
        python_executable: String,
        python_resolution: String,
        python_probe_ok: bool,
        python_probe: Option<pilot_runner::ProbeResult>,
        python_probe_error: Option<String>,
        nvidia_smi_available: bool,
        detected_gpus: usize,
        environment: EnvironmentKind,
        sqlite_ok: bool,
        sqlite_path: String,
        stored_runs: usize,
        stored_evidence: usize,
        sqlite_error: Option<String>,
        skills_present: bool,
        profiles_present: bool,
        policies_present: bool,
        policy_name: String,
        gpu_authorized_by_default: bool,
    }

    let (probe_ok, probe_val, probe_err) = match probe {
        Ok(p) => (true, Some(p), None),
        Err(e) => (
            false,
            None,
            Some(PolicyEngine::redact_secrets(&e.to_string())),
        ),
    };

    let out = DoctorOutput {
        binary_version: env!("CARGO_PKG_VERSION"),
        repo_root: ctx.repo_root.display().to_string(),
        python_executable: discovery.python_executable().display().to_string(),
        python_resolution: format!("{:?}", discovery.source),
        python_probe_ok: probe_ok,
        python_probe: probe_val,
        python_probe_error: probe_err,
        nvidia_smi_available,
        detected_gpus: env_snap.gpus.len(),
        environment: env_snap.environment,
        sqlite_ok: store_ok,
        sqlite_path: ctx.db_path.display().to_string(),
        stored_runs: run_count,
        stored_evidence: evidence_count,
        sqlite_error: store_err,
        skills_present,
        profiles_present,
        policies_present,
        policy_name: ctx.policy.name.clone(),
        gpu_authorized_by_default: ctx.policy.authorize_gpu,
    };

    if ctx.json {
        print_json(&out)?;
    } else {
        println!("ComputePilot V2 Doctor (v{})", out.binary_version);
        println!("  Repo root         : {}", out.repo_root);
        println!(
            "  Python executable : {} ({})",
            out.python_executable, out.python_resolution
        );
        if let Some(p) = &out.python_probe {
            println!(
                "  PyTorch / CUDA    : torch={} cuda_available={} devices={}",
                p.torch_version, p.cuda_available, p.cuda_device_count
            );
        } else {
            println!(
                "  PyTorch / CUDA    : FAILED ({})",
                out.python_probe_error.as_deref().unwrap_or("unknown")
            );
        }
        println!(
            "  GPU / nvidia-smi  : smi={} detected_gpus={} env={}",
            out.nvidia_smi_available, out.detected_gpus, out.environment
        );
        println!(
            "  SQLite store      : ok={} path={} runs={} evidence={}",
            out.sqlite_ok, out.sqlite_path, out.stored_runs, out.stored_evidence
        );
        println!(
            "  Assets            : skills={} profiles={} policies={}",
            out.skills_present, out.profiles_present, out.policies_present
        );
        println!(
            "  Active policy     : {} (authorize_gpu={})",
            out.policy_name, out.gpu_authorized_by_default
        );
    }
    Ok(())
}

fn cmd_setup(ctx: &RuntimeCtx, args: SetupArgs) -> Result<()> {
    let exe_path = std::env::current_exe()
        .unwrap_or_else(|_| PathBuf::from("computepilot"))
        .display()
        .to_string();
    let policy_str = ctx
        .policy_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "policies/default.toml".to_string());
    let skills_path = ctx.repo_root.join("skills").display().to_string();
    let db_str = ctx.db_path.display().to_string();

    let rendered = match args.agent {
        SetupAgent::Codex => {
            format!(
                "# ComputePilot V2 MCP Configuration for Codex\n\
                 # Skills directory: {skills_path}\n\
                 [mcp_servers.computepilot]\n\
                 command = {exe_json}\n\
                 args = [\"mcp\", \"--policy\", {policy_json}, \"--db\", {db_json}]\n\
                 startup_timeout_sec = 15\n\
                 tool_timeout_sec = 300\n\n\
                 [mcp_servers.computepilot.env]\n\
                 COMPUTEPILOT_POLICY = {policy_json}\n\
                 COMPUTEPILOT_AUTHORIZE_GPU = \"false\"\n\
                 COMPUTEPILOT_SKILLS_DIR = {skills_json}\n\
                 RUST_LOG = \"warn\"\n",
                exe_json = serde_json::to_string(&exe_path)?,
                policy_json = serde_json::to_string(&policy_str)?,
                db_json = serde_json::to_string(&db_str)?,
                skills_json = serde_json::to_string(&skills_path)?,
            )
        }
        SetupAgent::Antigravity => serde_json::to_string_pretty(&serde_json::json!({
            "mcpServers": {
                "computepilot": {
                    "command": exe_path,
                    "args": ["mcp", "--policy", policy_str, "--db", db_str],
                    "env": {
                        "COMPUTEPILOT_POLICY": policy_str,
                        "COMPUTEPILOT_AUTHORIZE_GPU": "false",
                        "COMPUTEPILOT_SKILLS_DIR": skills_path,
                        "RUST_LOG": "warn"
                    }
                }
            }
        }))?,
        SetupAgent::Opencode => serde_json::to_string_pretty(&serde_json::json!({
            "$schema": "https://opencode.ai/config.json",
            "mcp": {
                "computepilot": {
                    "type": "local",
                    "command": [exe_path, "mcp", "--policy", policy_str, "--db", db_str],
                    "enabled": true,
                    "environment": {
                        "COMPUTEPILOT_POLICY": policy_str,
                        "COMPUTEPILOT_AUTHORIZE_GPU": "false",
                        "COMPUTEPILOT_SKILLS_DIR": skills_path,
                        "RUST_LOG": "warn"
                    }
                }
            }
        }))?,
        SetupAgent::ClaudeCode => serde_json::to_string_pretty(&serde_json::json!({
            "mcpServers": {
                "computepilot": {
                    "type": "stdio",
                    "command": exe_path,
                    "args": ["mcp", "--policy", policy_str, "--db", db_str],
                    "env": {
                        "COMPUTEPILOT_POLICY": policy_str,
                        "COMPUTEPILOT_AUTHORIZE_GPU": "false",
                        "COMPUTEPILOT_SKILLS_DIR": skills_path,
                        "RUST_LOG": "warn"
                    }
                }
            }
        }))?,
    };

    let mut written_to = None;
    if let Some(out_path) = &args.output
        && !args.dry_run
    {
        let decision = PolicyEngine::check_path_writable(out_path, &ctx.policy);
        if !decision.is_allowed() {
            bail!(
                "refusing to write setup config: {}",
                decision.reasons.join("; ")
            );
        }
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, format!("{rendered}\n"))?;
        written_to = Some(out_path.display().to_string());
    }

    if ctx.json {
        print_json(&serde_json::json!({
            "agent": args.agent.as_str(),
            "binary_path": exe_path,
            "skills_path": skills_path,
            "dry_run": args.dry_run,
            "written_to": written_to,
            "config": rendered,
        }))?;
    } else if let Some(path) = written_to {
        println!("Wrote {} MCP config to {path}", args.agent.as_str());
    } else {
        println!("{rendered}");
    }
    Ok(())
}

fn cmd_detect(ctx: &RuntimeCtx, args: DetectArgs) -> Result<()> {
    let snapshot = detect_environment(ctx.profiles_dir().as_deref());
    let query = args
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"));

    let resolved_profile = if query.is_some() {
        resolve_hardware_profile(query, None, ctx.hardware_profiles_dir().as_deref())
    } else {
        snapshot.hardware_profile.clone()
    };

    if ctx.json {
        print_json(&serde_json::json!({
            "snapshot": snapshot,
            "resolved_profile": resolved_profile,
        }))?;
    } else {
        println!("Environment : {}", snapshot.environment);
        println!(
            "Host        : {} ({}) | CPUs={} | RAM={} MB",
            snapshot.system.os_name,
            snapshot.system.arch,
            snapshot.system.logical_cores,
            snapshot.system.total_ram_mb
        );
        println!(
            "Profile     : {} ({}) | precisions={:?}",
            resolved_profile.display_name,
            resolved_profile.architecture,
            resolved_profile.supported_precisions
        );
        println!("Fingerprint : {}", snapshot.environment_fingerprint);
        if snapshot.gpus.is_empty() {
            println!("GPUs        : none detected (CPU fallback)");
        } else {
            for g in &snapshot.gpus {
                println!(
                    "GPU [{}]     : {} (arch={}, cc={}, vram={} MB)",
                    g.index,
                    g.name,
                    g.architecture,
                    g.compute_capability.as_deref().unwrap_or("N/A"),
                    g.total_vram_mb
                        .map_or_else(|| "N/A".to_string(), |v| v.to_string())
                );
            }
        }
    }
    Ok(())
}

fn cmd_inspect(ctx: &RuntimeCtx, args: InspectArgs) -> Result<()> {
    let report = inspect_project(&args.path);
    if ctx.json {
        print_json(&report)?;
    } else {
        println!("Inspection Root : {}", report.root_path);
        println!(
            "Files           : scanned={} parsed={} skipped={}",
            report.files_scanned, report.files_parsed, report.files_skipped
        );
        println!("Frameworks      : {:?}", report.detected_frameworks);
        println!("Workloads       : {:?}", report.detected_workloads);
        println!("Preserve Proto  : {}", report.preserve_protocol_recommended);
        println!("Findings ({}):", report.findings.len());
        for f in &report.findings {
            println!(
                "  - [{}] {} ({}:{}): {}",
                f.severity, f.id, f.file, f.line, f.title
            );
        }
    }
    Ok(())
}

fn cmd_recommend(ctx: &RuntimeCtx, args: RecommendArgs) -> Result<()> {
    let snapshot = detect_environment(ctx.profiles_dir().as_deref());
    let target_trimmed = args.target.trim();
    let hardware = if target_trimmed.is_empty() || target_trimmed.eq_ignore_ascii_case("auto") {
        snapshot.hardware_profile
    } else {
        resolve_hardware_profile(
            Some(target_trimmed),
            None,
            ctx.hardware_profiles_dir().as_deref(),
        )
    };

    let inspection = args.project.as_deref().map(inspect_project);
    let preserve = if args.no_preserve_protocol {
        false
    } else {
        ctx.policy.preserve_training_protocol
    };

    let report = recommend_optimizations(
        &hardware,
        inspection.as_ref(),
        args.workload.as_deref(),
        preserve,
    );

    if ctx.json {
        print_json(&report)?;
    } else {
        println!(
            "Target Architecture : {} (preserve_protocol={})",
            report.hardware_architecture, report.preserve_protocol
        );
        println!("Recommendations ({}):", report.recommendations.len());
        for r in &report.recommendations {
            println!("  - {} [{:?}]: {}", r.technique, r.tier, r.title);
        }
        println!("Excluded ({}):", report.excluded.len());
        for e in &report.excluded {
            println!("  - {} ({})", e.technique, e.reason);
        }
    }
    Ok(())
}

fn cmd_plan(ctx: &RuntimeCtx, args: PlanArgs) -> Result<()> {
    let spec = load_workload(&args.workload)
        .with_context(|| format!("failed to load workload from '{}'", args.workload.display()))?;

    let techniques: Vec<String> = args
        .techniques
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let max_duration_sec = args
        .max_duration_sec
        .unwrap_or(ctx.policy.max_duration_sec.min(300.0))
        .min(ctx.policy.max_duration_sec);
    let max_cost_usd = args.max_cost_usd.unwrap_or(0.0);

    let budget = BudgetSpec {
        max_duration_sec,
        max_cost_usd,
        planned_training_hours: args.planned_training_hours.unwrap_or(1.0),
        expected_speedup_pct: args.expected_speedup_pct.unwrap_or(10.0),
    };

    let mut effective_policy = ctx.policy.clone();
    effective_policy.authorize_gpu = args.authorize_gpu
        && effective_policy.allow_gpu_execution
        && !effective_policy.name.eq_ignore_ascii_case("cpu-only");

    let (plan, roi) = plan_benchmark_with_roi(
        WorkloadRef::Spec(Box::new(spec)),
        args.target.trim().to_string(),
        args.environment.into(),
        techniques,
        &effective_policy,
        budget,
    );

    let policy_decision = if plan.target_gpu.eq_ignore_ascii_case("cpu") {
        PolicyDecision::allow("CPU benchmark plan does not require GPU authorization")
    } else {
        PolicyEngine::check_gpu_authorization(&plan, &effective_policy)
    };

    if let Some(out_path) = &args.output {
        let decision = PolicyEngine::check_path_writable(out_path, &ctx.policy);
        if !decision.is_allowed() {
            bail!("refusing to write plan: {}", decision.reasons.join("; "));
        }
        save_plan(&plan, out_path)?;
    }
    ctx.cache_plan(&plan);

    if ctx.json {
        print_json(&serde_json::json!({
            "plan": plan,
            "roi": roi,
            "policy_decision": policy_decision,
        }))?;
    } else {
        println!("Plan ID        : {}", plan.plan_id);
        println!(
            "Target         : {} ({})",
            plan.target_gpu, plan.environment
        );
        println!("GPU Authorized : {}", plan.gpu_authorized);
        println!("Candidates     : {:?}", plan.candidate_techniques);
        println!(
            "ROI            : worthwhile={} net_saved={:.2}h ({})",
            roi.worthwhile, roi.net_hours_saved, roi.rationale
        );
        if let Some(out) = &args.output {
            println!("Saved to       : {}", out.display());
        }
    }
    Ok(())
}

async fn cmd_benchmark(ctx: &RuntimeCtx, args: BenchmarkArgs) -> Result<()> {
    let mut plan = load_plan(&args.plan)
        .with_context(|| format!("failed to load benchmark plan '{}'", args.plan.display()))?;
    ctx.cache_plan(&plan);

    let mut effective_policy = ctx.policy.clone();
    if args.authorize_gpu {
        if !effective_policy.allow_gpu_execution
            || effective_policy.name.eq_ignore_ascii_case("cpu-only")
            || effective_policy.force_device.eq_ignore_ascii_case("cpu")
        {
            bail!(
                "Policy '{}' forbids GPU execution (cpu-only mode enforced)",
                effective_policy.name
            );
        }
        effective_policy.authorize_gpu = true;
        plan.gpu_authorized = true;
    } else if plan.gpu_authorized {
        effective_policy.authorize_gpu = true;
    }

    if let Some(mins) = args.budget_minutes {
        if !mins.is_finite() || mins <= 0.0 {
            bail!("--budget-minutes must be finite and > 0");
        }
        plan.budget.max_duration_sec = (mins * 60.0).min(effective_policy.max_duration_sec);
    }

    if let Some(repeats) = args.repeats {
        plan.aa_noise_repeats = repeats
            .max(2)
            .min(effective_policy.max_aa_noise_repeats.max(2));
    }

    let target_lower = plan.target_gpu.trim().to_ascii_lowercase();
    if target_lower == "auto" && !plan.gpu_authorized {
        effective_policy.force_device = "cpu".to_string();
    } else if target_lower != "cpu" {
        let decision = PolicyEngine::check_gpu_authorization(&plan, &effective_policy);
        if !decision.is_allowed() {
            bail!(
                "GPU execution denied by policy: {}",
                PolicyEngine::redact_secrets(&decision.reasons.join("; "))
            );
        }
    }

    let store = KnowledgeStore::open(&ctx.db_path)?;
    let env_snap = detect_environment(ctx.profiles_dir().as_deref());
    let commit = detect_git_commit(&ctx.repo_root);
    let controller = BenchmarkController::with_provenance(
        ctx.make_runner(),
        store,
        effective_policy,
        env_snap.environment_fingerprint,
        commit,
    );

    let mode = args.mode.trim().to_ascii_lowercase();
    match mode.as_str() {
        "baseline" => {
            let run = controller.run_baseline(&plan).await?;
            output_single_benchmark(ctx.json, &mode, &run)
        }
        "aa_noise" => {
            let aa = controller.run_aa_noise(&plan).await?;
            output_aa_noise(ctx.json, &aa)
        }
        "candidate" => {
            let technique = resolve_candidate_technique(args.technique.as_deref(), &plan)?;
            let run = controller
                .run_candidate(&plan, &technique, args.aa_noise_cv_pct)
                .await?;
            output_single_benchmark(ctx.json, &mode, &run)
        }
        "profile" => {
            let technique = args
                .technique
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&plan.baseline_technique);
            let summary = controller.profile_workload(&plan, technique, None).await?;
            output_profiler(ctx.json, technique, &summary)
        }
        "full" => {
            let tech_list: Vec<String> = if let Some(t) = args
                .technique
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                vec![t.to_string()]
            } else if !plan.candidate_techniques.is_empty() {
                plan.candidate_techniques.clone()
            } else {
                bail!("full mode requires `--technique` or `plan.candidate_techniques`");
            };
            let total_budget_sec =
                if plan.budget.max_duration_sec.is_finite() && plan.budget.max_duration_sec > 0.0 {
                    plan.budget
                        .max_duration_sec
                        .min(controller.policy().max_duration_sec)
                } else {
                    controller.policy().max_duration_sec
                };
            let full_started = Instant::now();

            let base_plan =
                remaining_budget_plan(&plan, total_budget_sec, full_started, "baseline")?;
            let baseline = controller.run_baseline(&base_plan).await?;

            let aa_plan = remaining_budget_plan(&plan, total_budget_sec, full_started, "aa_noise")?;
            let aa_noise = controller.run_aa_noise(&aa_plan).await?;

            let mut candidates = Vec::with_capacity(tech_list.len());
            for tech in &tech_list {
                let cand_plan = remaining_budget_plan(
                    &plan,
                    total_budget_sec,
                    full_started,
                    &format!("candidate '{tech}'"),
                )?;
                let c = controller
                    .run_candidate(&cand_plan, tech, Some(aa_noise.aa_noise_cv_pct))
                    .await?;
                candidates.push(c);
            }
            if ctx.json {
                print_json(&serde_json::json!({
                    "mode": "full",
                    "baseline": baseline,
                    "aa_noise": aa_noise,
                    "candidates": candidates,
                }))?;
            } else {
                println!(
                    "Baseline {} : median={:.3} ms",
                    baseline.run_id, baseline.step_latency_median_ms
                );
                println!("A/A Noise CV : {:.3}%", aa_noise.aa_noise_cv_pct);
                for c in &candidates {
                    println!(
                        "Candidate {} ({}) : median={:.3} ms",
                        c.run_id, c.technique, c.step_latency_median_ms
                    );
                }
            }
            Ok(())
        }
        other => bail!(
            "unsupported benchmark mode '{other}'; expected baseline, aa_noise, candidate, profile, or full"
        ),
    }
}

fn remaining_budget_plan(
    plan: &BenchmarkPlan,
    total_budget_sec: f64,
    started: Instant,
    stage: &str,
) -> Result<BenchmarkPlan> {
    let elapsed = started.elapsed().as_secs_f64();
    let remaining = total_budget_sec - elapsed;
    if !remaining.is_finite() || remaining <= 0.0 {
        bail!(
            "benchmark --mode full aborted before {stage}: cumulative elapsed {elapsed:.2}s exhausted max_duration_sec ({total_budget_sec:.2}s)"
        );
    }
    let mut scoped = plan.clone();
    scoped.budget.max_duration_sec = remaining;
    Ok(scoped)
}

fn resolve_candidate_technique(explicit: Option<&str>, plan: &BenchmarkPlan) -> Result<String> {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| plan.candidate_techniques.first().cloned())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "candidate mode requires `--technique` or non-empty `candidate_techniques` in plan"
            )
        })
}

fn output_single_benchmark(json: bool, mode: &str, run: &BenchmarkMetrics) -> Result<()> {
    if json {
        print_json(&serde_json::json!({
            "mode": mode,
            "run": run,
        }))?;
    } else {
        println!("Run ID         : {}", run.run_id);
        println!("Role/Technique : {:?} / {}", run.role, run.technique);
        println!("Status         : {:?}", run.status);
        println!(
            "Latency (ms)   : median={:.3} p95={:.3}",
            run.step_latency_median_ms, run.step_latency_p95_ms
        );
        println!("Throughput     : {:.2} samples/s", run.samples_per_sec);
    }
    Ok(())
}

fn output_aa_noise(json: bool, aa: &AaNoiseResult) -> Result<()> {
    if json {
        print_json(&serde_json::json!({
            "mode": "aa_noise",
            "aa_noise": aa,
        }))?;
    } else {
        println!("Plan ID            : {}", aa.plan_id);
        println!("Repeats            : {}", aa.repeats);
        println!("A/A Noise CV       : {:.3}%", aa.aa_noise_cv_pct);
        println!("Relative Drift     : {:.3}%", aa.relative_drift_pct);
    }
    Ok(())
}

fn output_profiler(json: bool, technique: &str, summary: &ProfilerSummary) -> Result<()> {
    if json {
        print_json(&serde_json::json!({
            "mode": "profile",
            "technique": technique,
            "profiler_summary": summary,
        }))?;
    } else {
        println!("Profiled Technique : {technique}");
        println!("Top Ops            : {:?}", summary.top_ops);
    }
    Ok(())
}

async fn cmd_validate(ctx: &RuntimeCtx, args: ValidateArgs) -> Result<()> {
    let store = KnowledgeStore::open(&ctx.db_path)?;
    let cand_run = store
        .get_run(&args.run)?
        .with_context(|| format!("candidate run '{}' not found in SQLite store", args.run))?;

    let baseline_run_id = match args.baseline {
        Some(b) => b,
        None => {
            let runs = store.list_runs(Some(&cand_run.metrics.plan_id), 200)?;
            runs.into_iter()
                .find(|r| r.metrics.role == BenchmarkRole::Baseline)
                .map(|r| r.metrics.run_id)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no baseline run found for plan '{}'; pass `--baseline <run-id>`",
                        cand_run.metrics.plan_id
                    )
                })?
        }
    };

    let base_run = store.get_run(&baseline_run_id)?;
    let plan = match &args.plan {
        Some(path) => load_plan(path)?,
        None => {
            let cached = ctx
                .plan_cache_path(&cand_run.metrics.plan_id)
                .filter(|p| p.is_file());
            match cached {
                Some(path) => load_plan(&path)?,
                None => bail!(
                    "pass `--plan <plan.json>` (cached plan for '{}' not found)",
                    cand_run.metrics.plan_id
                ),
            }
        }
    };

    let technique = args
        .technique
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&cand_run.metrics.technique)
        .to_string();

    let stored_aa_cv = match base_run.as_ref() {
        Some(base)
            if base.metrics.plan_id == cand_run.metrics.plan_id
                && cand_run.metrics.plan_id == plan.plan_id
                && base.environment_fingerprint == cand_run.environment_fingerprint =>
        {
            let plan_runs = store.list_runs(Some(&plan.plan_id), 200)?;
            plan_runs
                .iter()
                .find(|r| {
                    r.metrics.role == BenchmarkRole::AaNoise
                        && r.metrics.status == RunStatus::Completed
                        && r.metrics.plan_id == plan.plan_id
                        && r.environment_fingerprint == cand_run.environment_fingerprint
                        && r.metrics.aa_noise_cv_pct.is_some_and(f64::is_finite)
                })
                .and_then(|r| r.metrics.aa_noise_cv_pct)
        }
        _ => None,
    };

    // Strip unverified caller-supplied aa_noise_cv_pct when no stored AaNoise run exists.
    let base_metrics_bound = base_run.as_ref().map(|r| {
        let mut m = r.metrics.clone();
        if stored_aa_cv.is_none() {
            m.aa_noise_cv_pct = None;
        }
        m
    });
    let mut cand_metrics_bound = cand_run.metrics.clone();
    if stored_aa_cv.is_none() {
        cand_metrics_bound.aa_noise_cv_pct = None;
    }

    let mut effective_policy = ctx.policy.clone();
    if plan.target_gpu.eq_ignore_ascii_case("auto") && !plan.gpu_authorized {
        effective_policy.force_device = "cpu".to_string();
    }

    let controller = ValidationController::new(ctx.make_runner(), effective_policy);
    let report = controller
        .validate_plan(
            &plan,
            &technique,
            &args.run,
            &baseline_run_id,
            args.g3_steps,
            base_metrics_bound.as_ref(),
            Some(&cand_metrics_bound),
            stored_aa_cv,
        )
        .await?;

    store.save_validation(&report)?;

    if ctx.json {
        print_json(&report)?;
    } else {
        println!(
            "Validation Run   : {} (vs {})",
            report.run_id, report.baseline_run_id
        );
        println!("Overall Verdict  : {:?}", report.overall_status);
        println!(
            "Measured Speedup : {}",
            report
                .measured_speedup
                .map_or_else(|| "N/A".to_string(), |s| format!("{s:.3}x"))
        );
        for g in &report.gates {
            println!("  - {} [{:?}]: {}", g.gate, g.status, g.message);
        }
    }
    Ok(())
}

fn cmd_compare(ctx: &RuntimeCtx, args: CompareArgs) -> Result<()> {
    let store = KnowledgeStore::open(&ctx.db_path)?;
    let base = store
        .get_run(&args.baseline_id)?
        .with_context(|| format!("baseline run '{}' not found", args.baseline_id))?;
    let cand = store
        .get_run(&args.candidate_id)?
        .with_context(|| format!("candidate run '{}' not found", args.candidate_id))?;

    let cmp = compare_runs_with_policy(
        &base.metrics,
        &cand.metrics,
        args.aa_noise_cv_pct,
        &ctx.policy,
    );

    if ctx.json {
        print_json(&cmp)?;
    } else {
        println!(
            "Comparison : {} ({}) vs {} ({})",
            cmp.candidate_run_id,
            cmp.candidate_technique,
            cmp.baseline_run_id,
            cmp.baseline_technique
        );
        println!(
            "Speedup    : {}",
            cmp.speedup_latency_median
                .map_or_else(|| "N/A".to_string(), |v| format!("{v:.3}x"))
        );
        println!(
            "Noise Check: aa_noise_cv_pct={:?} exceeds_noise_floor={}",
            cmp.aa_noise_cv_pct, cmp.exceeds_noise_floor
        );
    }
    Ok(())
}

fn cmd_report(ctx: &RuntimeCtx, args: ReportArgs) -> Result<()> {
    let store = KnowledgeStore::open(&ctx.db_path)?;
    let cand = store
        .get_run(&args.run)?
        .with_context(|| format!("candidate run '{}' not found", args.run))?;

    let validation = store.get_validation(&args.run)?.map(|v| v.report);
    let baseline_id = match args.baseline {
        Some(b) => b,
        None => validation
            .as_ref()
            .map(|v| v.baseline_run_id.clone())
            .or_else(|| {
                store
                    .list_runs(Some(&cand.metrics.plan_id), 200)
                    .ok()
                    .and_then(|runs| {
                        runs.into_iter()
                            .find(|r| r.metrics.role == BenchmarkRole::Baseline)
                            .map(|r| r.metrics.run_id)
                    })
            })
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "could not infer baseline run for '{}'; pass `--baseline <run-id>`",
                    args.run
                )
            })?,
    };

    let base = store
        .get_run(&baseline_id)?
        .with_context(|| format!("baseline run '{}' not found", baseline_id))?;

    let cmp = compare_runs_with_policy(
        &base.metrics,
        &cand.metrics,
        args.aa_noise_cv_pct,
        &ctx.policy,
    );
    let env_snap = detect_environment(ctx.profiles_dir().as_deref());

    let effective_format = if ctx.json {
        ReportFormat::Json
    } else {
        args.format
    };

    let rendered = match effective_format {
        ReportFormat::Markdown => render_markdown_report(
            &base.metrics,
            &cand.metrics,
            &cmp,
            validation.as_ref(),
            Some(&env_snap),
        ),
        ReportFormat::Json => render_json_report(
            &base.metrics,
            &cand.metrics,
            &cmp,
            validation.as_ref(),
            Some(&env_snap),
        )?,
    };

    if let Some(out_path) = &args.output {
        let decision = PolicyEngine::check_path_writable(out_path, &ctx.policy);
        if !decision.is_allowed() {
            bail!("refusing to write report: {}", decision.reasons.join("; "));
        }
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_path, &rendered)?;
    }

    println!("{rendered}");
    Ok(())
}

fn cmd_knowledge(ctx: &RuntimeCtx, args: KnowledgeArgs) -> Result<()> {
    let store = KnowledgeStore::open(&ctx.db_path)?;
    match args.action {
        KnowledgeAction::Search {
            query,
            gpu_architecture,
            workload,
            status,
            limit,
        } => {
            let parsed_status = match status.as_deref() {
                Some(s) => Some(s.parse::<EvidenceStatus>().map_err(anyhow::Error::msg)?),
                None => None,
            };
            let records = store.search_knowledge(
                query.as_deref(),
                gpu_architecture.as_deref(),
                workload.as_deref(),
                parsed_status,
                limit,
            )?;
            if ctx.json {
                print_json(&serde_json::json!({
                    "count": records.len(),
                    "records": records,
                }))?;
            } else {
                println!("Evidence records ({}):", records.len());
                for r in &records {
                    println!(
                        "  - {} [{}] workload={} arch={} tech={} speedup={:?}",
                        r.evidence_id,
                        r.status,
                        r.workload,
                        r.gpu_architecture,
                        r.technique,
                        r.speedup
                    );
                }
            }
        }
        KnowledgeAction::Record {
            workload,
            gpu_architecture,
            gpu_model,
            precision,
            technique,
            status,
            baseline_run,
            candidate_run,
            evidence_id,
            speedup,
            source_commit,
            fingerprint,
            notes,
        } => {
            let parsed_status: EvidenceStatus = status.parse().map_err(anyhow::Error::msg)?;
            let env_fp = match fingerprint {
                Some(fp) => fp,
                None => detect_environment(ctx.profiles_dir().as_deref()).environment_fingerprint,
            };
            let commit = source_commit.unwrap_or_else(|| detect_git_commit(&ctx.repo_root));
            let ev_id = evidence_id
                .unwrap_or_else(|| format!("ev-{}-{}", workload, Utc::now().timestamp_millis()));

            let mut record = EvidenceRecord {
                evidence_id: ev_id,
                workload,
                gpu_architecture,
                gpu_model,
                precision,
                technique,
                status: parsed_status,
                baseline_run_id: baseline_run,
                candidate_run_id: candidate_run,
                source_commit: commit,
                environment_fingerprint: env_fp,
                speedup,
                quality_gate: BTreeMap::new(),
                content_sha256: String::new(),
                created_at: Utc::now().to_rfc3339(),
            };
            record.content_sha256 = compute_evidence_sha256(&record)?;
            let stored = store.record_evidence(&record, notes.as_deref())?;
            if ctx.json {
                print_json(&stored)?;
            } else {
                println!(
                    "Recorded evidence {} (sha256={})",
                    stored.evidence_id, stored.content_sha256
                );
            }
        }
        KnowledgeAction::List { plan_id, limit } => {
            let runs = store.list_runs(plan_id.as_deref(), limit)?;
            let evidence = store.search_knowledge(None, None, None, None, limit)?;
            if ctx.json {
                print_json(&serde_json::json!({
                    "runs": runs,
                    "evidence": evidence,
                }))?;
            } else {
                println!("Stored Runs ({}):", runs.len());
                for r in &runs {
                    println!(
                        "  - {} plan={} role={:?} tech={} status={:?}",
                        r.metrics.run_id,
                        r.metrics.plan_id,
                        r.metrics.role,
                        r.metrics.technique,
                        r.metrics.status
                    );
                }
                println!("Evidence Records ({}):", evidence.len());
                for e in &evidence {
                    println!(
                        "  - {} [{}] {} ({}) sha256={}",
                        e.evidence_id,
                        e.status,
                        e.workload,
                        e.technique,
                        &e.content_sha256[..12.min(e.content_sha256.len())]
                    );
                }
            }
        }
        KnowledgeAction::Invalidate {
            workload,
            fingerprint,
        } => {
            let current_fp = match fingerprint {
                Some(fp) => fp,
                None => detect_environment(ctx.profiles_dir().as_deref()).environment_fingerprint,
            };
            let count = match &workload {
                Some(wl) => store.invalidate_stale_for_workload(wl, &current_fp)?,
                None => store.invalidate_stale(&current_fp)?,
            };
            if ctx.json {
                print_json(&serde_json::json!({
                    "invalidated_count": count,
                    "workload": workload,
                    "current_fingerprint": current_fp,
                }))?;
            } else {
                println!("Invalidated {count} stale evidence record(s).");
            }
        }
    }
    Ok(())
}

fn cmd_export(ctx: &RuntimeCtx, args: ExportArgs) -> Result<()> {
    let decision = PolicyEngine::check_path_writable(&args.out, &ctx.policy);
    if !decision.is_allowed() {
        bail!(
            "refusing to export bundle to protected path: {}",
            decision.reasons.join("; ")
        );
    }
    if matches!(args.target, ExportTarget::Modal) {
        for out_file in [
            args.out.join("plan.json"),
            args.out.join("modal_runner.py"),
            args.out.join("modal_dry_run.json"),
        ] {
            let file_decision = PolicyEngine::check_path_writable(&out_file, &ctx.policy);
            if !file_decision.is_allowed() {
                bail!(
                    "refusing to export modal file '{}' to protected path: {}",
                    out_file.display(),
                    file_decision.reasons.join("; ")
                );
            }
        }
    }

    let plan = load_plan(&args.plan)
        .with_context(|| format!("failed to load benchmark plan '{}'", args.plan.display()))?;
    let plan_json = serde_json::to_string(&plan)?;
    if matches!(args.target, ExportTarget::Modal)
        && PolicyEngine::redact_secrets(&plan_json) != plan_json
    {
        bail!("refusing to export modal plan: potential secret pattern detected in plan JSON");
    }

    let discovery = PythonDiscovery::discover(&ctx.repo_root);
    let target_str = args.target.as_str();

    let py_script = r#"
import json, sys
from pathlib import Path

target = sys.argv[1]
plan_dict = json.loads(sys.argv[2])
out_dir = Path(sys.argv[3])
gpu_type = sys.argv[4]
timeout_sec = float(sys.argv[5])
max_cost_usd = float(sys.argv[6])

if target == "colab":
    from adapters.colab.exporter import export_bundle
    paths = export_bundle(plan_dict, out_dir)
    result = {k: str(v) for k, v in paths.items()}
elif target == "kaggle":
    from adapters.kaggle.exporter import export_bundle
    paths = export_bundle(plan_dict, out_dir)
    result = {k: str(v) for k, v in paths.items()}
elif target == "modal":
    from adapters._bundle_common import _assert_no_secrets, assert_path_writable
    from adapters.modal.modal_adapter import ModalAdapter, ModalRunnerConfig
    _assert_no_secrets(plan_dict)
    assert_path_writable(out_dir)
    plan_path = out_dir / "plan.json"
    runner_path = out_dir / "modal_runner.py"
    receipt_path = out_dir / "modal_dry_run.json"
    for p in (plan_path, runner_path, receipt_path):
        assert_path_writable(p)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ModalRunnerConfig(
        gpu_type=gpu_type,
        timeout_sec=timeout_sec,
        max_cost_usd=max_cost_usd,
        dry_run=True,
        authorize_cloud_spend=False,
    )
    adapter = ModalAdapter(cfg)
    dry = adapter.submit(plan_dict, dry_run=True, authorize_cloud_spend=False)
    plan_path.write_text(json.dumps(plan_dict, indent=2) + "\n", encoding="utf-8")
    runner_path.write_text(dry["modal_template"], encoding="utf-8")
    receipt_path.write_text(json.dumps(dry, indent=2) + "\n", encoding="utf-8")
    result = {
        "bundle_dir": str(out_dir),
        "plan_path": str(plan_path),
        "modal_runner_path": str(runner_path),
        "modal_dry_run_path": str(receipt_path),
        "estimated_cost_usd": dry["estimated_cost_usd"],
        "dry_run": dry["dry_run"],
    }
else:
    raise ValueError(f"Unsupported export target: {target}")

print(json.dumps(result))
"#;

    let timeout_sec = args.timeout_sec.unwrap_or(
        plan.budget
            .max_duration_sec
            .min(ctx.policy.max_duration_sec),
    );
    let max_cost_usd = args
        .max_cost_usd
        .unwrap_or(plan.budget.max_cost_usd.min(ctx.policy.max_cost_usd));

    let output = Command::new(discovery.python_executable())
        .arg("-c")
        .arg(py_script)
        .arg(target_str)
        .arg(&plan_json)
        .arg(&args.out)
        .arg(&args.gpu_type)
        .arg(timeout_sec.to_string())
        .arg(max_cost_usd.to_string())
        .env("PYTHONPATH", discovery.pythonpath())
        .current_dir(&ctx.repo_root)
        .output()
        .with_context(|| {
            format!(
                "failed to execute python exporter using '{}'",
                discovery.python_executable().display()
            )
        })?;

    if !output.status.success() {
        let stderr = PolicyEngine::redact_secrets(&String::from_utf8_lossy(&output.stderr));
        bail!("bundle export failed: {stderr}");
    }

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let parsed: serde_json::Value =
        serde_json::from_str(stdout_str.trim()).context("failed to parse exporter output JSON")?;

    if ctx.json {
        print_json(&serde_json::json!({
            "target": target_str,
            "exported": parsed,
        }))?;
    } else {
        println!("Exported {target_str} bundle to {}", args.out.display());
        println!("{}", serde_json::to_string_pretty(&parsed)?);
    }
    Ok(())
}

fn cmd_import(ctx: &RuntimeCtx, args: ImportArgs) -> Result<()> {
    let raw = fs::read_to_string(&args.evidence)
        .with_context(|| format!("failed to read evidence file '{}'", args.evidence.display()))?;
    let mut raw_obj: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&raw)
        .with_context(|| format!("invalid JSON object in '{}'", args.evidence.display()))?;

    let actual_sha = raw_obj
        .get("content_sha256")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s.len() == 64)
        .ok_or_else(|| anyhow::anyhow!("missing or malformed 64-char `content_sha256`"))?;

    // Check Python canonical sorted-JSON SHA-256 (used by Colab/Kaggle exporters).
    let py_canonical_sha = compute_canonical_python_sha256(&raw_obj)?;

    // Normalize `environment_fingerprint` if exported as a JSON object from Colab/Kaggle.
    if let Some(fp_val) = raw_obj.get("environment_fingerprint").cloned()
        && !fp_val.is_string()
    {
        let canonical_fp = serialize_canonical_ascii(&canonicalize_value(&fp_val))?;
        raw_obj.insert(
            "environment_fingerprint".to_string(),
            serde_json::Value::String(canonical_fp),
        );
    }

    let mut record: EvidenceRecord = serde_json::from_value(serde_json::Value::Object(raw_obj))
        .context("evidence JSON does not match EvidenceRecord fields")?;
    let rust_sha = compute_evidence_sha256(&record)?;

    if actual_sha != py_canonical_sha && actual_sha != rust_sha {
        bail!(
            "SHA-256 integrity verification failed for '{}': file={actual_sha}, expected_py={py_canonical_sha}, expected_rust={rust_sha}",
            args.evidence.display()
        );
    }

    if actual_sha != rust_sha {
        // Preserve the original external bundle digest in quality_gate and re-seal with Rust canonical hash
        // so `KnowledgeStore::verify_integrity` validates cleanly.
        record.quality_gate.insert(
            "imported_bundle_sha256".to_string(),
            serde_json::Value::String(actual_sha.clone()),
        );
        record.content_sha256 = compute_evidence_sha256(&record)?;
    }

    let store = KnowledgeStore::open(&ctx.db_path)?;
    let stored = store.record_evidence(&record, args.notes.as_deref())?;
    let verification = store.verify_integrity(&stored.evidence_id)?;
    if !verification.valid {
        bail!(
            "post-import integrity check failed: {}",
            verification.message
        );
    }

    if ctx.json {
        print_json(&serde_json::json!({
            "imported": stored,
            "integrity": verification,
        }))?;
    } else {
        println!(
            "Imported evidence {} [{}] (sha256={})",
            stored.evidence_id, stored.status, stored.content_sha256
        );
    }
    Ok(())
}

fn compute_canonical_python_sha256(
    map: &serde_json::Map<String, serde_json::Value>,
) -> Result<String> {
    const CANONICAL_FIELDS: [&str; 12] = [
        "baseline_run_id",
        "candidate_run_id",
        "environment_fingerprint",
        "evidence_id",
        "gpu_architecture",
        "gpu_model",
        "precision",
        "quality_gate",
        "source_commit",
        "speedup",
        "technique",
        "workload",
    ];
    let mut filtered = serde_json::Map::new();
    for key in CANONICAL_FIELDS {
        let val = map.get(key).cloned().unwrap_or(serde_json::Value::Null);
        filtered.insert(key.to_string(), val);
    }
    let serialized = canonical_json_string(&serde_json::Value::Object(filtered))?;
    let digest = Sha256::digest(serialized.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn canonicalize_value(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<String, serde_json::Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), canonicalize_value(v)))
                .collect();
            let out: serde_json::Map<String, serde_json::Value> = sorted.into_iter().collect();
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(canonicalize_value).collect())
        }
        other => other.clone(),
    }
}

fn serialize_canonical_ascii(val: &serde_json::Value) -> Result<String> {
    let raw = serde_json::to_string(val)?;
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let code = ch as u32;
            if code <= 0xFFFF {
                let _ = write!(&mut out, "\\u{code:04x}");
            } else {
                let adjusted = code - 0x1_0000;
                let high = 0xD800 + (adjusted >> 10);
                let low = 0xDC00 + (adjusted & 0x3FF);
                let _ = write!(&mut out, "\\u{high:04x}\\u{low:04x}");
            }
        }
    }
    Ok(out)
}

fn print_json<T: Serialize>(value: &T) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    println!("{text}");
    Ok(())
}
