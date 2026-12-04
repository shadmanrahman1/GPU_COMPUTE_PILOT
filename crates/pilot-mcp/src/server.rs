//! RMCP stdio server exposing the 9 ComputePilot V2 tools with zero shell-execution tools.

use crate::tools::{
    CompareAndReportInput, CompareAndReportOutput, DetectEnvironmentInput, DetectEnvironmentOutput,
    InspectProjectInput, InspectProjectOutput, ManageRunInput, ManageRunOutput, McpServerState,
    PlanBenchmarkInput, PlanBenchmarkOutput, QueryKnowledgeInput, QueryKnowledgeOutput,
    RecommendOptimizationsInput, RecommendOptimizationsOutput, RunBenchmarkInput,
    RunBenchmarkOutput, ValidateCandidateInput, ValidateCandidateOutput, handle_compare_and_report,
    handle_detect_environment, handle_inspect_project, handle_manage_run, handle_plan_benchmark,
    handle_query_knowledge, handle_recommend_optimizations, handle_run_benchmark,
    handle_validate_candidate,
};
use rmcp::{
    ErrorData, ServerHandler, ServiceExt,
    handler::server::wrapper::{Json, Parameters},
    tool, tool_handler, tool_router,
    transport::stdio,
};
use tracing::info;

/// Official ComputePilot V2 RMCP server with 9 consolidated tools and strict GPU default-deny.
#[derive(Clone)]
pub struct ComputePilotMcpServer {
    state: McpServerState,
}

impl ComputePilotMcpServer {
    /// Creates a new [`ComputePilotMcpServer`] wrapping `state`.
    pub fn new(state: McpServerState) -> Self {
        Self { state }
    }

    /// Returns the underlying [`McpServerState`].
    pub fn state(&self) -> &McpServerState {
        &self.state
    }
}

#[tool_router]
impl ComputePilotMcpServer {
    /// Detect host CPU/RAM/OS, NVIDIA GPUs via NVML/nvidia-smi, and compatible hardware profile.
    #[tool(
        name = "detect_environment",
        description = "Detect hardware, driver/CUDA/PyTorch environment, and compatible hardware profile (CPU-only safe).",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn detect_environment(
        &self,
        Parameters(input): Parameters<DetectEnvironmentInput>,
    ) -> Result<Json<DetectEnvironmentOutput>, ErrorData> {
        handle_detect_environment(&self.state, input).map(Json)
    }

    /// Perform a read-only static Python AST inspection of a target project directory.
    #[tool(
        name = "inspect_project",
        description = "Read-only static Python AST audit of a project directory for GPU bottlenecks and protocol markers.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn inspect_project(
        &self,
        Parameters(input): Parameters<InspectProjectInput>,
    ) -> Result<Json<InspectProjectOutput>, ErrorData> {
        handle_inspect_project(input).map(Json)
    }

    /// Recommend hardware-supported Tier 1/2/3 optimizations with explicit exclusions.
    #[tool(
        name = "recommend_optimizations",
        description = "Generate hardware-aware Tier 1/2/3 optimization recommendations and exclusions (measured_speedup is always null).",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn recommend_optimizations(
        &self,
        Parameters(input): Parameters<RecommendOptimizationsInput>,
    ) -> Result<Json<RecommendOptimizationsOutput>, ErrorData> {
        handle_recommend_optimizations(&self.state, input).map(Json)
    }

    /// Freeze workload specification, evaluate ROI & budget caps, and emit a BenchmarkPlan.
    #[tool(
        name = "plan_benchmark",
        description = "Freeze workload spec, check budget & ROI, and produce a BenchmarkPlan (default gpu_authorized=false).",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn plan_benchmark(
        &self,
        Parameters(input): Parameters<PlanBenchmarkInput>,
    ) -> Result<Json<PlanBenchmarkOutput>, ErrorData> {
        handle_plan_benchmark(&self.state, input).map(Json)
    }

    /// Execute baseline, A/A noise, candidate, or profiler runs under strict GPU policy enforcement.
    #[tool(
        name = "run_benchmark",
        description = "Execute baseline, aa_noise, candidate, or profile run via BenchmarkController with strict GPU default-deny.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn run_benchmark(
        &self,
        Parameters(input): Parameters<RunBenchmarkInput>,
    ) -> Result<Json<RunBenchmarkOutput>, ErrorData> {
        handle_run_benchmark(&self.state, input).await.map(Json)
    }

    /// Run G0-G5 numerical & scientific validation and persist the ValidationReport.
    #[tool(
        name = "validate_candidate",
        description = "Run G0-G5 numerical and scientific validation gates and persist results to KnowledgeStore.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn validate_candidate(
        &self,
        Parameters(input): Parameters<ValidateCandidateInput>,
    ) -> Result<Json<ValidateCandidateOutput>, ErrorData> {
        handle_validate_candidate(&self.state, input)
            .await
            .map(Json)
    }

    /// Compare stored baseline vs candidate runs and render Markdown/JSON evidence reports.
    #[tool(
        name = "compare_and_report",
        description = "Compare stored baseline vs candidate runs and generate a Markdown or JSON evidence report.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn compare_and_report(
        &self,
        Parameters(input): Parameters<CompareAndReportInput>,
    ) -> Result<Json<CompareAndReportOutput>, ErrorData> {
        handle_compare_and_report(&self.state, input).map(Json)
    }

    /// Search SQLite FTS5 + metadata for validated, provisional, failed, or invalidated evidence.
    #[tool(
        name = "query_knowledge",
        description = "Search SQLite FTS5 empirical knowledge store for past optimization evidence and postmortems.",
        annotations(
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn query_knowledge(
        &self,
        Parameters(input): Parameters<QueryKnowledgeInput>,
    ) -> Result<Json<QueryKnowledgeOutput>, ErrorData> {
        handle_query_knowledge(&self.state, input).map(Json)
    }

    /// Query active/stored run status or cancel an active run in RunRegistry.
    #[tool(
        name = "manage_run",
        description = "Query active or stored run status, or cancel an active run in RunRegistry.",
        annotations(
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub async fn manage_run(
        &self,
        Parameters(input): Parameters<ManageRunInput>,
    ) -> Result<Json<ManageRunOutput>, ErrorData> {
        handle_manage_run(&self.state, input).map(Json)
    }
}

#[tool_handler(
    name = "computepilot",
    instructions = "ComputePilot V2 MCP server: detect hardware first, inspect projects read-only, respect default-deny GPU policy, and validate G0-G5 before claiming speedups."
)]
impl ServerHandler for ComputePilotMcpServer {}

/// Starts the RMCP stdio server over stdin/stdout (logs must remain on stderr).
pub async fn serve_stdio(state: McpServerState) -> anyhow::Result<()> {
    info!(
        repo_root = %state.repo_root.display(),
        db_path = %state.db_path.display(),
        policy = %state.policy.name,
        "starting ComputePilot V2 MCP stdio server"
    );
    let server = ComputePilotMcpServer::new(state);
    let running = server.serve(stdio()).await?;
    running.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pilot_core::{
        BenchmarkMetrics, BenchmarkRole, EvidenceRecord, EvidenceStatus, GpuTelemetry,
        PolicyConfig, RunStatus,
    };
    use pilot_knowledge::compute_evidence_sha256;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    fn make_state(tmp: &TempDir) -> McpServerState {
        McpServerState::new(
            repo_root(),
            tmp.path().join("knowledge.sqlite"),
            PolicyConfig::default(),
        )
        .expect("create mcp state")
    }

    #[test]
    fn tool_router_registers_exactly_9_tools_without_shell() {
        let tools = ComputePilotMcpServer::tool_router().list_all();
        let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
        assert_eq!(tools.len(), 9);
        for expected in [
            "detect_environment",
            "inspect_project",
            "recommend_optimizations",
            "plan_benchmark",
            "run_benchmark",
            "validate_candidate",
            "compare_and_report",
            "query_knowledge",
            "manage_run",
        ] {
            assert!(names.contains(&expected), "missing tool {expected}");
        }
        assert!(
            !names
                .iter()
                .any(|n| n.contains("shell") || n.contains("bash") || n.contains("exec"))
        );
    }

    #[tokio::test]
    async fn mcp_handlers_detect_inspect_recommend_plan_and_deny_gpu_by_default() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(&tmp);

        let det = handle_detect_environment(
            &state,
            DetectEnvironmentInput {
                profiles_dir: None,
                target_gpu: Some("T4".to_string()),
            },
        )
        .unwrap();
        assert_eq!(det.resolved_profile.architecture, "turing");

        let insp = handle_inspect_project(InspectProjectInput {
            path: repo_root()
                .join("examples/vanilla-ddpm")
                .display()
                .to_string(),
        })
        .unwrap();
        assert!(insp.report.files_scanned >= 1);

        let rec = handle_recommend_optimizations(
            &state,
            RecommendOptimizationsInput {
                target_gpu: Some("T4".to_string()),
                project_path: None,
                workload_kind: Some("vanilla_ddpm".to_string()),
                preserve_protocol: Some(true),
            },
        )
        .unwrap();
        assert!(
            rec.report
                .excluded
                .iter()
                .any(|e| e.technique == "bf16_tensor_core")
        );
        assert!(
            rec.report
                .recommendations
                .iter()
                .all(|r| r.measured_speedup.is_none())
        );

        let planned = handle_plan_benchmark(
            &state,
            PlanBenchmarkInput {
                workload_path: Some(
                    repo_root()
                        .join("benchmarks/synthetic/workload.toml")
                        .display()
                        .to_string(),
                ),
                target_gpu: Some("cuda".to_string()),
                techniques: vec!["channels_last".to_string()],
                authorize_gpu: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!planned.plan.gpu_authorized);
        assert!(!planned.policy_decision.is_allowed());

        // Attempting to run a CUDA plan without authorization must be denied.
        let denied = handle_run_benchmark(
            &state,
            RunBenchmarkInput {
                plan_path: None,
                plan: Some(planned.plan),
                mode: "baseline".to_string(),
                technique: None,
                aa_noise_cv_pct: None,
                repeats: None,
                authorize_gpu: None,
                profile_steps: None,
            },
        )
        .await;
        assert!(denied.is_err());
    }

    #[tokio::test]
    async fn mcp_handlers_cpu_benchmark_validate_compare_knowledge_and_manage() {
        let tmp = TempDir::new().unwrap();
        let state = make_state(&tmp);
        let plan_path = tmp.path().join("plan.json");

        let planned = handle_plan_benchmark(
            &state,
            PlanBenchmarkInput {
                workload_path: Some(
                    repo_root()
                        .join("benchmarks/synthetic/workload.toml")
                        .display()
                        .to_string(),
                ),
                target_gpu: Some("cpu".to_string()),
                techniques: vec!["channels_last".to_string()],
                authorize_gpu: Some(false),
                output_path: Some(plan_path.display().to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!planned.plan.gpu_authorized);
        assert!(plan_path.exists());

        let base_out = handle_run_benchmark(
            &state,
            RunBenchmarkInput {
                plan_path: Some(plan_path.display().to_string()),
                plan: None,
                mode: "baseline".to_string(),
                technique: None,
                aa_noise_cv_pct: None,
                repeats: None,
                authorize_gpu: None,
                profile_steps: None,
            },
        )
        .await
        .unwrap();
        let base_run = base_out.run.expect("baseline run");

        let cand_out = handle_run_benchmark(
            &state,
            RunBenchmarkInput {
                plan_path: Some(plan_path.display().to_string()),
                plan: None,
                mode: "candidate".to_string(),
                technique: Some("channels_last".to_string()),
                aa_noise_cv_pct: Some(1.0),
                repeats: None,
                authorize_gpu: None,
                profile_steps: None,
            },
        )
        .await
        .unwrap();
        let cand_run = cand_out.run.expect("candidate run");

        let val = handle_validate_candidate(
            &state,
            ValidateCandidateInput {
                plan_path: Some(plan_path.display().to_string()),
                plan: None,
                run_id: cand_run.run_id.clone(),
                baseline_run_id: base_run.run_id.clone(),
                candidate_technique: Some("channels_last".to_string()),
                g3_steps: Some(3),
                aa_noise_cv_pct: Some(1.0),
            },
        )
        .await
        .unwrap();
        assert_eq!(val.report.run_id, cand_run.run_id);
        // Without a stored BenchmarkRole::AaNoise run for plan_id, caller-supplied aa_noise_cv_pct
        // must NOT satisfy G5: G5 must stay NotEvaluated.
        let g5_no_aa = val
            .report
            .gates
            .iter()
            .find(|g| g.gate == pilot_core::GateId::G5)
            .unwrap();
        assert_eq!(g5_no_aa.status, pilot_core::GateStatus::NotEvaluated);

        // Even if an AaNoise run exists for the same plan_id, a mismatched environment_fingerprint
        // must NOT satisfy G5: G5 must stay NotEvaluated.
        {
            let store = state.open_store().unwrap();
            let mut mismatched_aa = base_run.clone();
            mismatched_aa.run_id = "run-aa-mismatch-fp".to_string();
            mismatched_aa.role = pilot_core::BenchmarkRole::AaNoise;
            mismatched_aa.aa_noise_cv_pct = Some(0.5);
            store
                .save_run(&mismatched_aa, "fp-different-hardware", "commit-test")
                .unwrap();
        }
        let val_mismatch = handle_validate_candidate(
            &state,
            ValidateCandidateInput {
                plan_path: Some(plan_path.display().to_string()),
                plan: None,
                run_id: cand_run.run_id.clone(),
                baseline_run_id: base_run.run_id.clone(),
                candidate_technique: Some("channels_last".to_string()),
                g3_steps: Some(3),
                aa_noise_cv_pct: Some(0.5),
            },
        )
        .await
        .unwrap();
        let g5_mismatch = val_mismatch
            .report
            .gates
            .iter()
            .find(|g| g.gate == pilot_core::GateId::G5)
            .unwrap();
        assert_eq!(g5_mismatch.status, pilot_core::GateStatus::NotEvaluated);

        let cmp = handle_compare_and_report(
            &state,
            CompareAndReportInput {
                baseline_run_id: base_run.run_id.clone(),
                candidate_run_id: cand_run.run_id.clone(),
                aa_noise_cv_pct: Some(1.0),
                format: Some("both".to_string()),
            },
        )
        .unwrap();
        assert!(cmp.markdown_report.is_some());
        assert!(cmp.json_report.is_some());

        // Record evidence and query via FTS5.
        let store = state.open_store().unwrap();
        let mut ev = EvidenceRecord {
            evidence_id: "ev-mcp-test-1".to_string(),
            workload: "synthetic-tensor".to_string(),
            gpu_architecture: "cpu".to_string(),
            gpu_model: "CPU".to_string(),
            precision: "fp32".to_string(),
            technique: "channels_last".to_string(),
            status: EvidenceStatus::Provisional,
            baseline_run_id: base_run.run_id.clone(),
            candidate_run_id: cand_run.run_id.clone(),
            source_commit: "test".to_string(),
            environment_fingerprint: "fp-test".to_string(),
            speedup: cmp.comparison.speedup_latency_median,
            quality_gate: BTreeMap::new(),
            content_sha256: String::new(),
            created_at: "2026-12-04T00:00:00Z".to_string(),
        };
        ev.content_sha256 = compute_evidence_sha256(&ev).unwrap();
        store.record_evidence(&ev, None).unwrap();

        let q = handle_query_knowledge(
            &state,
            QueryKnowledgeInput {
                query: Some("channels_last".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(q.count, 1);

        let status = handle_manage_run(
            &state,
            ManageRunInput {
                action: "status".to_string(),
                run_id: Some(cand_run.run_id.clone()),
            },
        )
        .unwrap();
        assert!(status.stored_run.is_some());

        // Verify cancel on nonexistent run returns clean invalid_params error.
        let cancel_err = handle_manage_run(
            &state,
            ManageRunInput {
                action: "cancel".to_string(),
                run_id: Some("nonexistent-run".to_string()),
            },
        );
        assert!(cancel_err.is_err());

        // Silence unused import warnings if BenchmarkMetrics etc. were only used by type inference.
        let _dummy = BenchmarkMetrics {
            run_id: "x".to_string(),
            plan_id: "p".to_string(),
            role: BenchmarkRole::Baseline,
            technique: "baseline".to_string(),
            status: RunStatus::Completed,
            step_latency_median_ms: 1.0,
            step_latency_p95_ms: 1.2,
            samples_per_sec: 1.0,
            wall_clock_sec: 1.0,
            compile_time_sec: 0.0,
            peak_vram_allocated_mb: None,
            peak_vram_reserved_mb: None,
            aa_noise_cv_pct: None,
            gpu_telemetry: GpuTelemetry::default(),
            profiler_summary: None,
        };
    }
}
