//! Deterministic G0..G5 correctness, scientific preservation, and speedup validation controller.

pub mod gates;

pub use gates::{
    NumericGateThresholds, ValidationController, ValidationError, ValidationMetricsInput,
    evaluate_from_metrics, evaluate_from_worker_report, evaluate_g5,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pilot_core::{
        BenchmarkMetrics, BenchmarkPlan, BenchmarkRole, BudgetSpec, EnvironmentKind, GateId,
        GateStatus, GpuTelemetry, PolicyConfig, RunStatus, ScientificTolerances, ValidationVerdict,
        WorkloadKind, WorkloadRef, WorkloadSpec,
    };
    use pilot_runner::{PythonDiscovery, SubprocessRunner};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    fn base_input() -> ValidationMetricsInput {
        ValidationMetricsInput {
            baseline_loss: Some(0.5),
            candidate_loss: Some(0.5001),
            candidate_finite: true,
            grads_finite: true,
            forward_cosine: Some(0.99999),
            forward_rel_l2: Some(1e-4),
            forward_has_non_finite: false,
            grad_cosine: Some(0.9999),
            grad_rel_l2: Some(5e-4),
            grad_norm_ratio: Some(1.01),
            num_params_compared: 8,
            loss_drift_pct: Some(0.1),
            trajectory_all_finite: true,
            baseline_scientific: None,
            candidate_scientific: None,
        }
    }

    fn make_bench(run_id: &str, median_ms: f64, status: RunStatus) -> BenchmarkMetrics {
        BenchmarkMetrics {
            run_id: run_id.to_string(),
            plan_id: "plan-1".to_string(),
            role: BenchmarkRole::Candidate,
            technique: "channels_last".to_string(),
            status,
            step_latency_median_ms: median_ms,
            step_latency_p95_ms: median_ms * 1.1,
            samples_per_sec: 1000.0 / median_ms,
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
    fn g0_to_g3_pass_without_g4_yields_provisional_candidate() {
        let policy = PolicyConfig::default();
        let tol = ScientificTolerances::default();
        let report = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &base_input(),
            &tol,
            &policy,
            None,
            None,
            None,
        );

        assert_eq!(
            report.overall_status,
            ValidationVerdict::ProvisionalCandidate
        );
        let g4 = report.gates.iter().find(|g| g.gate == GateId::G4).unwrap();
        assert_eq!(g4.status, GateStatus::NotEvaluated);
        let g5 = report.gates.iter().find(|g| g.gate == GateId::G5).unwrap();
        assert_eq!(g5.status, GateStatus::NotEvaluated);
    }

    #[test]
    fn g0_to_g4_pass_with_scientific_metrics_yields_accepted() {
        let policy = PolicyConfig::default();
        let tol = ScientificTolerances {
            max_dsc_drop: Some(0.01),
            max_hd95_increase: Some(1.0),
            ..Default::default()
        };

        let mut input = base_input();
        input.baseline_scientific = Some(BTreeMap::from([
            ("dsc".to_string(), 0.85),
            ("hd95".to_string(), 4.0),
            ("assd".to_string(), 1.2),
            ("nsd".to_string(), 0.90),
        ]));
        input.candidate_scientific = Some(BTreeMap::from([
            ("dsc".to_string(), 0.848),
            ("hd95".to_string(), 4.2),
            ("assd".to_string(), 1.25),
            ("nsd".to_string(), 0.895),
        ]));

        // G0..G4 Pass with G5 NotEvaluated (no benchmark metrics) -> ProvisionalCandidate (NEVER Accepted)
        let val_only = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            None,
            None,
            None,
        );
        assert_eq!(
            val_only.overall_status,
            ValidationVerdict::ProvisionalCandidate
        );
        let val_only_g5 = val_only
            .gates
            .iter()
            .find(|g| g.gate == GateId::G5)
            .unwrap();
        assert_eq!(val_only_g5.status, GateStatus::NotEvaluated);

        // G0..G4 Pass with benchmark metrics but missing A/A noise CV -> G5 NotEvaluated -> ProvisionalCandidate
        let base_no_cv = make_bench("b1", 10.0, RunStatus::Completed);
        let cand_no_cv = make_bench("c1", 8.0, RunStatus::Completed);
        let no_cv_report = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            Some(&base_no_cv),
            Some(&cand_no_cv),
            None,
        );
        assert_eq!(
            no_cv_report.overall_status,
            ValidationVerdict::ProvisionalCandidate
        );
        let no_cv_g5 = no_cv_report
            .gates
            .iter()
            .find(|g| g.gate == GateId::G5)
            .unwrap();
        assert_eq!(no_cv_g5.status, GateStatus::NotEvaluated);

        // Full benchmark acceptance with G5 passing (25% speedup > 1.5% + 5.0%)
        let base = make_bench("b1", 10.0, RunStatus::Completed);
        let cand = make_bench("c1", 8.0, RunStatus::Completed);
        let full_accept = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            Some(&base),
            Some(&cand),
            Some(1.5),
        );
        assert_eq!(full_accept.overall_status, ValidationVerdict::Accepted);
        assert_eq!(full_accept.measured_speedup, Some(1.25));

        // G5 fails if thermal drift occurred
        let cand_drift = make_bench("c1", 5.0, RunStatus::InvalidThermalDrift);
        let drift_rejected = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            Some(&base),
            Some(&cand_drift),
            Some(1.0),
        );
        assert_eq!(drift_rejected.overall_status, ValidationVerdict::Rejected);
        assert_eq!(drift_rejected.measured_speedup, None);

        // G5 fails if speedup (4%) <= aa_noise_cv_pct (2%) + min_speedup_over_noise_pct (5%)
        let cand_slow = make_bench("c1", 9.6, RunStatus::Completed);
        let noise_rejected = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            Some(&base),
            Some(&cand_slow),
            Some(2.0),
        );
        assert_eq!(noise_rejected.overall_status, ValidationVerdict::Rejected);
    }

    #[test]
    fn g4_failure_rejects_even_when_g0_to_g3_pass() {
        let policy = PolicyConfig::default();
        let tol = ScientificTolerances {
            max_dsc_drop: Some(0.01),
            ..Default::default()
        };
        let mut input = base_input();
        input.baseline_scientific = Some(BTreeMap::from([("dsc".to_string(), 0.85)]));
        input.candidate_scientific = Some(BTreeMap::from([("dsc".to_string(), 0.70)]));

        let report = evaluate_from_metrics(
            "c1",
            "b1",
            "channels_last",
            &input,
            &tol,
            &policy,
            None,
            None,
            None,
        );
        assert_eq!(report.overall_status, ValidationVerdict::Rejected);
        let g4 = report.gates.iter().find(|g| g.gate == GateId::G4).unwrap();
        assert_eq!(g4.status, GateStatus::Fail);
    }

    #[tokio::test]
    async fn validation_controller_runs_synthetic_and_monai_workloads() {
        let discovery = PythonDiscovery::discover(repo_root());
        let runner = SubprocessRunner::new(discovery);
        let policy = PolicyConfig::default();
        let controller = ValidationController::new(runner, policy);

        // 1. Synthetic workload has no evaluate_scientific -> G4 NotEvaluated -> ProvisionalCandidate
        let syn_plan = BenchmarkPlan {
            plan_id: "plan-syn".to_string(),
            workload: WorkloadRef::Spec(Box::new(WorkloadSpec {
                id: "synthetic-tensor".to_string(),
                name: "Synthetic".to_string(),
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
                scientific_tolerances: ScientificTolerances {
                    max_loss_drift_pct: Some(2.0),
                    ..Default::default()
                },
                description: None,
            })),
            target_gpu: "cpu".to_string(),
            environment: EnvironmentKind::Local,
            baseline_technique: "baseline".to_string(),
            candidate_techniques: vec!["channels_last".to_string()],
            aa_noise_repeats: 2,
            interleaved: true,
            gpu_authorized: false,
            budget: BudgetSpec {
                max_duration_sec: 120.0,
                max_cost_usd: 0.0,
                planned_training_hours: 1.0,
                expected_speedup_pct: 10.0,
            },
            created_at: "2026-12-04T00:00:00Z".to_string(),
        };

        let syn_report = controller
            .validate_plan(
                &syn_plan,
                "channels_last",
                "run-syn-c",
                "run-syn-b",
                Some(3),
                None,
                None,
                None,
            )
            .await
            .expect("synthetic validation succeeds");
        assert_eq!(
            syn_report.overall_status,
            ValidationVerdict::ProvisionalCandidate
        );
        let g4 = syn_report
            .gates
            .iter()
            .find(|g| g.gate == GateId::G4)
            .unwrap();
        assert_eq!(g4.status, GateStatus::NotEvaluated);

        // 2. MONAI UNet workload defines evaluate_scientific -> G4 Pass -> Accepted
        let monai_plan = BenchmarkPlan {
            plan_id: "plan-monai".to_string(),
            workload: WorkloadRef::Spec(Box::new(WorkloadSpec {
                id: "monai-unet".to_string(),
                name: "Medical UNet".to_string(),
                kind: WorkloadKind::SegmentationUnet,
                entry_module: Some("examples/monai-unet/workload.py:MonaiUNetWorkload".to_string()),
                command: None,
                working_dir: None,
                batch_size: 2,
                steps: 4,
                warmup_steps: 1,
                seed: 42,
                preserve_training_protocol: true,
                protected_paths: vec![],
                scientific_tolerances: ScientificTolerances {
                    max_dsc_drop: Some(0.01),
                    max_hd95_increase: Some(1.0),
                    max_loss_drift_pct: Some(5.0),
                    ..Default::default()
                },
                description: None,
            })),
            target_gpu: "cpu".to_string(),
            environment: EnvironmentKind::Local,
            baseline_technique: "baseline".to_string(),
            candidate_techniques: vec!["channels_last".to_string()],
            aa_noise_repeats: 2,
            interleaved: true,
            gpu_authorized: false,
            budget: BudgetSpec {
                max_duration_sec: 120.0,
                max_cost_usd: 0.0,
                planned_training_hours: 1.0,
                expected_speedup_pct: 10.0,
            },
            created_at: "2026-12-04T00:00:00Z".to_string(),
        };

        let monai_report = controller
            .validate_plan(
                &monai_plan,
                "channels_last",
                "run-monai-c",
                "run-monai-b",
                Some(3),
                None,
                None,
                None,
            )
            .await
            .expect("monai validation succeeds");
        assert_eq!(
            monai_report.overall_status,
            ValidationVerdict::ProvisionalCandidate
        );
        let monai_g4 = monai_report
            .gates
            .iter()
            .find(|g| g.gate == GateId::G4)
            .unwrap();
        assert_eq!(monai_g4.status, GateStatus::Pass);
        let monai_g5 = monai_report
            .gates
            .iter()
            .find(|g| g.gate == GateId::G5)
            .unwrap();
        assert_eq!(monai_g5.status, GateStatus::NotEvaluated);

        // With passing G5 benchmark metrics + A/A noise CV, MONAI validation achieves Accepted
        let base_m = make_bench("run-monai-b", 20.0, RunStatus::Completed);
        let cand_m = make_bench("run-monai-c", 15.0, RunStatus::Completed);
        let monai_full = controller
            .validate_plan(
                &monai_plan,
                "channels_last",
                "run-monai-c",
                "run-monai-b",
                Some(3),
                Some(&base_m),
                Some(&cand_m),
                Some(1.0),
            )
            .await
            .expect("monai full G0..G5 validation succeeds");
        assert_eq!(monai_full.overall_status, ValidationVerdict::Accepted);
        assert!(monai_full.measured_speedup.is_some());
    }
}
