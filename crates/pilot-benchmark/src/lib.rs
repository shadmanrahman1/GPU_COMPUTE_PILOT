//! Benchmark planning, orchestration controller, side-by-side comparison, and report rendering.

pub mod compare;
pub mod controller;
pub mod planner;
pub mod report;

pub use compare::{
    compare_runs, compare_runs_with_policy, compile_overhead_sec, throughput_gain_pct,
};
pub use controller::{
    AaNoiseResult, BenchmarkController, BenchmarkError, InterleavedAbResult, check_thermal_drift,
    detect_git_commit,
};
pub use planner::{estimate_plan_roi, plan_benchmark, plan_benchmark_with_roi};
pub use report::{BenchmarkReportPayload, render_json_report, render_markdown_report};

#[cfg(test)]
mod tests {
    use super::*;
    use pilot_core::{
        BenchmarkMetrics, BenchmarkRole, BudgetSpec, EnvironmentKind, GpuTelemetry, PolicyConfig,
        RunStatus, ScientificTolerances, WorkloadKind, WorkloadRef, WorkloadSpec,
    };
    use pilot_knowledge::KnowledgeStore;
    use pilot_runner::{PythonDiscovery, SubprocessRunner};
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    fn sample_workload() -> WorkloadSpec {
        WorkloadSpec {
            id: "synthetic-tensor".to_string(),
            name: "Synthetic ConvNet".to_string(),
            kind: WorkloadKind::Custom,
            entry_module: Some(
                "benchmarks/synthetic/tensor_workload.py:SyntheticTensorWorkload".to_string(),
            ),
            command: None,
            working_dir: None,
            batch_size: 4,
            steps: 4,
            warmup_steps: 1,
            seed: 42,
            preserve_training_protocol: true,
            protected_paths: vec![],
            scientific_tolerances: ScientificTolerances::default(),
            description: None,
        }
    }

    fn make_metrics(
        run_id: &str,
        role: BenchmarkRole,
        technique: &str,
        median_ms: f64,
        samples_per_sec: f64,
    ) -> BenchmarkMetrics {
        BenchmarkMetrics {
            run_id: run_id.to_string(),
            plan_id: "plan-1".to_string(),
            role,
            technique: technique.to_string(),
            status: RunStatus::Completed,
            step_latency_median_ms: median_ms,
            step_latency_p95_ms: median_ms * 1.1,
            samples_per_sec,
            wall_clock_sec: 1.0,
            compile_time_sec: 0.0,
            peak_vram_allocated_mb: None,
            peak_vram_reserved_mb: None,
            aa_noise_cv_pct: None,
            gpu_telemetry: GpuTelemetry::default(),
            profiler_summary: None,
        }
    }

    #[test]
    fn planner_enforces_default_deny_and_computes_roi() {
        let policy = PolicyConfig::default();
        let budget = BudgetSpec {
            max_duration_sec: 180.0,
            max_cost_usd: 0.0,
            planned_training_hours: 10.0,
            expected_speedup_pct: 25.0,
        };
        let (plan, roi) = plan_benchmark_with_roi(
            WorkloadRef::Spec(Box::new(sample_workload())),
            "NVIDIA L4",
            EnvironmentKind::Local,
            vec!["channels_last".to_string()],
            &policy,
            budget,
        );
        assert!(
            !plan.gpu_authorized,
            "default-deny must keep gpu_authorized=false"
        );
        assert_eq!(plan.baseline_technique, "baseline");
        assert_eq!(plan.candidate_techniques, vec!["channels_last"]);
        assert!(roi.worthwhile);
        assert!(roi.net_hours_saved > 0.0);

        let mut auth_policy = policy.clone();
        auth_policy.authorize_gpu = true;
        let auth_plan = plan_benchmark(
            WorkloadRef::Id("w1".to_string()),
            "NVIDIA L4",
            EnvironmentKind::Local,
            vec!["eager_fp32".to_string(), "amp_bf16".to_string()],
            &auth_policy,
            BudgetSpec {
                max_duration_sec: 180.0,
                max_cost_usd: 1.0,
                planned_training_hours: 5.0,
                expected_speedup_pct: 20.0,
            },
        );
        assert!(auth_plan.gpu_authorized);
        assert_eq!(auth_plan.baseline_technique, "eager_fp32");
        assert_eq!(auth_plan.candidate_techniques, vec!["amp_bf16"]);
    }

    #[test]
    fn thermal_drift_marks_invalid_on_clock_drop_or_high_temp() {
        let policy = PolicyConfig::default();
        let mut m1 = make_metrics("r1", BenchmarkRole::Baseline, "baseline", 10.0, 100.0);
        m1.aa_noise_cv_pct = Some(1.25);
        m1.gpu_telemetry.clock_sm_mhz_start = Some(1500.0);
        m1.gpu_telemetry.clock_sm_mhz_end = Some(1200.0); // 20% drop > 10%
        assert!(check_thermal_drift(&mut m1, &policy).is_some());
        assert_eq!(m1.status, RunStatus::InvalidThermalDrift);
        assert_eq!(m1.aa_noise_cv_pct, None);

        let mut m2 = make_metrics("r2", BenchmarkRole::Candidate, "amp_bf16", 8.0, 125.0);
        m2.aa_noise_cv_pct = Some(0.95);
        m2.gpu_telemetry.temperature_c = Some(90.0); // > 85.0
        assert!(check_thermal_drift(&mut m2, &policy).is_some());
        assert_eq!(m2.status, RunStatus::InvalidThermalDrift);
        assert_eq!(m2.aa_noise_cv_pct, None);
    }

    #[test]
    fn compare_runs_and_report_never_fabricate_missing_telemetry() {
        let base = make_metrics("b1", BenchmarkRole::Baseline, "baseline", 20.0, 200.0);
        let mut cand = make_metrics("c1", BenchmarkRole::Candidate, "channels_last", 10.0, 400.0);
        cand.compile_time_sec = 1.5;

        let cmp = compare_runs(&base, &cand, Some(2.0));
        assert_eq!(cmp.speedup_latency_median, Some(2.0));
        assert_eq!(cmp.latency_delta_pct, Some(-50.0));
        assert_eq!(cmp.speedup_throughput, Some(2.0));
        assert_eq!(cmp.vram_delta_mb, None);
        assert!(cmp.exceeds_noise_floor);
        assert_eq!(throughput_gain_pct(&base, &cand), Some(100.0));
        assert_eq!(compile_overhead_sec(&base, &cand), 1.5);

        let md = render_markdown_report(&base, &cand, &cmp, None, None);
        assert!(md.contains("N/A"));
        assert!(md.contains("2.000x"));

        let json = render_json_report(&base, &cand, &cmp, None, None).unwrap();
        let val: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(val["baseline"]["peak_vram_allocated_mb"].is_null());
        assert!(val["comparison"]["vram_delta_mb"].is_null());

        // Invalid / thermal-drifted runs must null out speedup claims and exceed_noise_floor
        let mut cand_drift = cand.clone();
        cand_drift.status = RunStatus::InvalidThermalDrift;
        let cmp_drift = compare_runs(&base, &cand_drift, Some(1.0));
        assert_eq!(cmp_drift.speedup_throughput, None);
        assert_eq!(cmp_drift.speedup_latency_median, None);
        assert_eq!(cmp_drift.latency_delta_pct, None);
        assert!(!cmp_drift.exceeds_noise_floor);

        let mut base_failed = base.clone();
        base_failed.status = RunStatus::Failed;
        let cmp_failed = compare_runs(&base_failed, &cand, Some(1.0));
        assert_eq!(cmp_failed.speedup_throughput, None);
        assert_eq!(cmp_failed.speedup_latency_median, None);
        assert_eq!(cmp_failed.latency_delta_pct, None);
        assert!(!cmp_failed.exceeds_noise_floor);
    }

    #[tokio::test]
    async fn controller_runs_synthetic_cpu_benchmark_and_records_in_store() {
        let discovery = PythonDiscovery::discover(repo_root());
        let runner = SubprocessRunner::new(discovery);
        let store = KnowledgeStore::open_in_memory().expect("in-memory store");
        let policy = PolicyConfig::default();

        let plan = plan_benchmark(
            WorkloadRef::Spec(Box::new(sample_workload())),
            "cpu",
            EnvironmentKind::Local,
            vec!["channels_last".to_string()],
            &policy,
            BudgetSpec {
                max_duration_sec: 120.0,
                max_cost_usd: 0.0,
                planned_training_hours: 1.0,
                expected_speedup_pct: 10.0,
            },
        );

        let controller =
            BenchmarkController::with_provenance(runner, store, policy, "fp-test-cpu", "deadbeef");

        let base = controller.run_baseline(&plan).await.expect("baseline run");
        assert_eq!(base.status, RunStatus::Completed);
        assert_eq!(base.peak_vram_allocated_mb, None);

        let aa = controller.run_aa_noise(&plan).await.expect("aa noise run");
        assert_eq!(aa.repeats, 2);
        assert_eq!(aa.runs.len(), 2);

        let cand = controller
            .run_candidate(&plan, "channels_last", Some(aa.aa_noise_cv_pct))
            .await
            .expect("candidate run");
        assert_eq!(cand.status, RunStatus::Completed);

        let prof = controller
            .profile_workload(&plan, "baseline", Some(2))
            .await
            .expect("profile workload succeeds");
        assert!(!prof.top_ops.is_empty());

        let interleaved = controller
            .run_interleaved_ab(&plan, "channels_last", Some(1))
            .await
            .expect("interleaved A/B succeeds");
        assert!(interleaved.interleaved);
        assert_eq!(interleaved.runs.len(), 2);

        let stored = {
            let guard = controller.store().lock().unwrap();
            guard.list_runs(Some(&plan.plan_id), 20).unwrap()
        };
        assert_eq!(stored.len(), 7);
        assert!(
            stored
                .iter()
                .all(|r| r.environment_fingerprint == "fp-test-cpu")
        );
        assert!(stored.iter().all(|r| r.source_commit == "deadbeef"));
    }
}
