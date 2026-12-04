//! Async Python worker subprocess manager, discovery, and run registry for ComputePilot V2.

pub mod manager;
pub mod worker;

pub use manager::{ActiveRun, RunRegistry, RunnerError, SubprocessRunner};
pub use worker::{
    DEFAULT_CACHE_PYTHON, ProbeResult, PythonDiscovery, PythonResolutionSource, WorkerAction,
    WorkerErrorDetail, WorkerRequest, WorkerResponse,
};

#[cfg(test)]
mod tests {
    use super::*;
    use pilot_core::{
        BenchmarkPlan, BudgetSpec, EnvironmentKind, PolicyConfig, RunStatus, WorkloadRef,
    };
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Duration;
    use tempfile::TempDir;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn python_discovery_respects_priority_and_pythonpath() {
        let tmp = TempDir::new().expect("tempdir");
        let repo = tmp.path();
        let venv_py = repo.join(".venv").join("bin").join("python");
        fs::create_dir_all(venv_py.parent().unwrap()).unwrap();
        fs::write(&venv_py, "#!/bin/sh\n").unwrap();

        let cache_py = tmp.path().join("cache-python");
        fs::write(&cache_py, "#!/bin/sh\n").unwrap();

        // 1. COMPUTEPILOT_PYTHON overrides everything
        let d1 =
            PythonDiscovery::discover_with_inputs(repo, Some("/custom/python"), &cache_py, None);
        assert_eq!(d1.source, PythonResolutionSource::EnvVar);
        assert_eq!(d1.python_executable(), Path::new("/custom/python"));
        assert!(
            d1.pythonpath()
                .contains(&repo.join("python").display().to_string())
        );
        assert!(d1.pythonpath().contains(&repo.display().to_string()));

        // 2. Repo .venv takes precedence over cache venv
        let d2 = PythonDiscovery::discover_with_inputs(repo, None, &cache_py, None);
        assert_eq!(d2.source, PythonResolutionSource::RepoVenv);
        assert_eq!(d2.python_executable(), venv_py);

        // 3. Cache venv used when .venv absent
        fs::remove_file(&venv_py).unwrap();
        let d3 = PythonDiscovery::discover_with_inputs(repo, None, &cache_py, None);
        assert_eq!(d3.source, PythonResolutionSource::CacheVenv);
        assert_eq!(d3.python_executable(), cache_py);

        // 4. Fallback to python3 when neither exists
        let missing_cache = tmp.path().join("missing-cache-python");
        let d4 = PythonDiscovery::discover_with_inputs(repo, None, &missing_cache, None);
        assert_eq!(d4.source, PythonResolutionSource::SystemFallback);
        assert_eq!(d4.python_executable(), Path::new("python3"));
    }

    #[test]
    fn gpu_authorization_blocks_cuda_without_explicit_auth() {
        let discovery = PythonDiscovery::discover(repo_root());
        let runner = SubprocessRunner::new(discovery);
        let policy = PolicyConfig::default();

        let req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "workload": "benchmarks/synthetic/tensor_workload.py:SyntheticTensorWorkload",
                "device": "cuda"
            }),
        );

        let denied = runner.check_authorization(&req, None, &policy);
        assert!(matches!(denied, Err(RunnerError::PolicyDenied(_))));

        let mut plan = BenchmarkPlan {
            plan_id: "p1".to_string(),
            workload: WorkloadRef::Id("w1".to_string()),
            target_gpu: "NVIDIA L4".to_string(),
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

        assert!(matches!(
            runner.check_authorization(&req, Some(&plan), &policy),
            Err(RunnerError::PolicyDenied(_))
        ));

        plan.gpu_authorized = true;
        assert!(
            runner
                .check_authorization(&req, Some(&plan), &policy)
                .is_ok()
        );

        // CPU-only policy still denies even when plan.gpu_authorized == true
        let mut cpu_policy = policy.clone();
        cpu_policy.force_device = "cpu".to_string();
        assert!(matches!(
            runner.check_authorization(&req, Some(&plan), &cpu_policy),
            Err(RunnerError::PolicyDenied(_))
        ));

        // device='auto' with plan targeting GPU and gpu_authorized=false must be denied
        let auto_req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "workload": "benchmarks/synthetic/tensor_workload.py:SyntheticTensorWorkload",
                "device": "auto"
            }),
        );
        plan.gpu_authorized = false;
        assert!(matches!(
            runner.check_authorization(&auto_req, Some(&plan), &policy),
            Err(RunnerError::PolicyDenied(_))
        ));

        // device='auto' with spoofed payload gpu_authorized=true and no authorized plan must be denied
        let spoof_auto_req = WorkerRequest::new(
            WorkerAction::Benchmark,
            serde_json::json!({
                "workload": "benchmarks/synthetic/tensor_workload.py:SyntheticTensorWorkload",
                "device": "auto",
                "gpu_authorized": true
            }),
        );
        assert!(matches!(
            runner.check_authorization(&spoof_auto_req, None, &policy),
            Err(RunnerError::PolicyDenied(_))
        ));
    }

    #[tokio::test]
    async fn real_python_probe_roundtrip() {
        let discovery = PythonDiscovery::discover(repo_root());
        let runner = SubprocessRunner::new(discovery);
        let probe = runner.probe().await.expect("probe roundtrip succeeds");
        assert!(!probe.python_version.is_empty());
        assert!(!probe.torch_version.is_empty());
        assert!(probe.cpu_count >= 1);
        assert!(
            probe
                .supported_techniques
                .iter()
                .any(|t| t == "channels_last")
        );

        let runs = runner.registry().list();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, RunStatus::Completed);
    }

    #[tokio::test]
    async fn run_registry_cancels_active_subprocess_cleanly() {
        let tmp = TempDir::new().expect("tempdir");
        // Write a tiny fake computepilot_worker module that sleeps until killed.
        let pkg_dir = tmp.path().join("python").join("computepilot_worker");
        fs::create_dir_all(&pkg_dir).unwrap();
        fs::write(pkg_dir.join("__init__.py"), "").unwrap();
        fs::write(
            pkg_dir.join("__main__.py"),
            "import sys, time\nsys.stdin.read()\ntime.sleep(30)\n",
        )
        .unwrap();

        let mut discovery = PythonDiscovery::discover(tmp.path());
        discovery.python_executable = PythonDiscovery::discover(repo_root()).python_executable;
        let runner = SubprocessRunner::new(discovery).with_timeout(Duration::from_secs(30));
        let registry = runner.registry().clone();

        let runner_clone = runner.clone();
        let handle = tokio::spawn(async move {
            let policy = PolicyConfig::default();
            runner_clone
                .execute_raw(
                    WorkerRequest::probe(),
                    None,
                    &policy,
                    None,
                    Some("run-cancel-test"),
                )
                .await
        });

        // Wait briefly for process registration
        for _ in 0..40 {
            if let Some(r) = registry.get("run-cancel-test")
                && r.status == RunStatus::Running
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let cancelled = registry.cancel("run-cancel-test").expect("cancel succeeds");
        assert_eq!(cancelled.status, RunStatus::Cancelled);

        let res = handle.await.expect("task join");
        assert!(matches!(res, Err(RunnerError::Cancelled { .. })));
        let stored = registry.get("run-cancel-test").expect("run still tracked");
        assert_eq!(stored.status, RunStatus::Cancelled);
    }

    #[tokio::test]
    async fn timeout_kills_child_and_redacts_secrets() {
        let tmp = TempDir::new().expect("tempdir");
        let pkg_dir = tmp.path().join("python").join("computepilot_worker");
        fs::create_dir_all(&pkg_dir).unwrap();
        fs::write(pkg_dir.join("__init__.py"), "").unwrap();
        fs::write(
            pkg_dir.join("__main__.py"),
            "import sys, json\nsys.stdin.read()\nprint(json.dumps({'request_id':'r1','ok':False,'result':None,'error':{'code':'ERR','message':'token sk-1234567890abcdefghij leaked'}}))\n",
        )
        .unwrap();

        let mut discovery = PythonDiscovery::discover(tmp.path());
        discovery.python_executable = PythonDiscovery::discover(repo_root()).python_executable;
        let runner = SubprocessRunner::new(discovery);
        let policy = PolicyConfig::default();

        let err = runner
            .execute(
                WorkerRequest::with_id("r1", WorkerAction::Probe, serde_json::json!({})),
                None,
                &policy,
                Some(Duration::from_secs(5)),
                Some("run-redact-test"),
            )
            .await
            .expect_err("worker returned ok=false");

        let msg = err.to_string();
        assert!(!msg.contains("sk-1234567890abcdefghij"));
        assert!(msg.contains("[REDACTED]"));

        // Now test timeout
        fs::write(
            pkg_dir.join("__main__.py"),
            "import sys, time\nsys.stdin.read()\ntime.sleep(10)\n",
        )
        .unwrap();

        let timeout_err = runner
            .execute_raw(
                WorkerRequest::probe(),
                None,
                &policy,
                Some(Duration::from_millis(150)),
                Some("run-timeout-test"),
            )
            .await
            .expect_err("should time out");
        assert!(matches!(timeout_err, RunnerError::Timeout { .. }));
        let tracked = runner.registry().get("run-timeout-test").unwrap();
        assert_eq!(tracked.status, RunStatus::Failed);
    }
}
