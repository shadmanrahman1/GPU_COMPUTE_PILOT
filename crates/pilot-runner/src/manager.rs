//! Async subprocess runner, GPU policy guard, timeout/cancellation, and RunRegistry.

use crate::worker::{
    ProbeResult, PythonDiscovery, WorkerAction, WorkerErrorDetail, WorkerRequest, WorkerResponse,
};
use chrono::Utc;
use pilot_core::{
    BenchmarkPlan, BudgetSpec, EnvironmentKind, PolicyConfig, PolicyEngine, RunStatus, WorkloadRef,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::watch;
use tracing::{debug, warn};
use uuid::Uuid;

/// Errors produced while authorizing, spawning, cancelling, or parsing worker runs.
#[derive(Debug, Error)]
pub enum RunnerError {
    #[error("GPU execution policy denied: {0}")]
    PolicyDenied(String),

    #[error("failed to spawn Python worker '{executable}': {reason}")]
    SpawnFailed { executable: String, reason: String },

    #[error("worker I/O error: {0}")]
    Io(String),

    #[error("worker run '{run_id}' timed out after {timeout_sec}s")]
    Timeout { run_id: String, timeout_sec: u64 },

    #[error("worker run '{run_id}' was cancelled")]
    Cancelled { run_id: String },

    #[error("worker run '{run_id}' failed (exit={exit_code:?}): {stderr}")]
    ProcessFailed {
        run_id: String,
        exit_code: Option<i32>,
        stderr: String,
    },

    #[error("invalid JSON response from worker for run '{run_id}': {reason}")]
    InvalidResponse {
        run_id: String,
        reason: String,
        raw_stdout: String,
    },

    #[error("worker error [{code}] for request '{request_id}': {message}")]
    WorkerError {
        request_id: String,
        code: String,
        message: String,
    },

    #[error("run '{0}' not found in registry")]
    RunNotFound(String),

    #[error("serialization error: {0}")]
    Serialization(String),
}

/// Live or completed run tracked by [`RunRegistry`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveRun {
    pub run_id: String,
    pub request_id: String,
    pub action: WorkerAction,
    pub status: RunStatus,
    pub started_at: String,
    #[serde(default)]
    pub finished_at: Option<String>,
    #[serde(default)]
    pub pid: Option<u32>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(skip)]
    cancel_tx: Option<watch::Sender<bool>>,
}

/// Thread-safe registry tracking active and completed worker runs for MCP and CLI control.
#[derive(Debug, Clone, Default)]
pub struct RunRegistry {
    runs: Arc<Mutex<HashMap<String, ActiveRun>>>,
}

impl RunRegistry {
    /// Creates an empty run registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Exposes the underlying shared map for inspection.
    pub fn inner(&self) -> &Arc<Mutex<HashMap<String, ActiveRun>>> {
        &self.runs
    }

    /// Registers a new pending run and returns a cancellation receiver.
    pub fn register(
        &self,
        run_id: impl Into<String>,
        request_id: impl Into<String>,
        action: WorkerAction,
    ) -> watch::Receiver<bool> {
        let run_id = run_id.into();
        let request_id = request_id.into();
        let (tx, rx) = watch::channel(false);
        let entry = ActiveRun {
            run_id: run_id.clone(),
            request_id,
            action,
            status: RunStatus::Pending,
            started_at: Utc::now().to_rfc3339(),
            finished_at: None,
            pid: None,
            message: None,
            cancel_tx: Some(tx),
        };
        let mut guard = self.runs.lock().expect("run registry mutex poisoned");
        guard.insert(run_id, entry);
        rx
    }

    /// Marks a registered run as running with its child process PID.
    pub fn set_running(&self, run_id: &str, pid: Option<u32>) {
        let mut guard = self.runs.lock().expect("run registry mutex poisoned");
        if let Some(run) = guard.get_mut(run_id)
            && matches!(run.status, RunStatus::Pending | RunStatus::Running)
        {
            run.status = RunStatus::Running;
            run.pid = pid;
        }
    }

    /// Transitions a run to a terminal status with a secret-redacted message.
    pub fn complete(&self, run_id: &str, status: RunStatus, message: Option<String>) {
        let mut guard = self.runs.lock().expect("run registry mutex poisoned");
        if let Some(run) = guard.get_mut(run_id) {
            if run.status != RunStatus::Cancelled {
                run.status = status;
            }
            run.finished_at = Some(Utc::now().to_rfc3339());
            run.message = message.map(|m| PolicyEngine::redact_secrets(&m));
            run.cancel_tx = None;
        }
    }

    /// Returns a snapshot of the run with `run_id`, if tracked.
    pub fn get(&self, run_id: &str) -> Option<ActiveRun> {
        let guard = self.runs.lock().expect("run registry mutex poisoned");
        guard.get(run_id).cloned()
    }

    /// Lists all tracked runs sorted by start timestamp descending.
    pub fn list(&self) -> Vec<ActiveRun> {
        let guard = self.runs.lock().expect("run registry mutex poisoned");
        let mut items: Vec<ActiveRun> = guard.values().cloned().collect();
        items.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        items
    }

    /// Requests cancellation of an active run, signalling its subprocess to terminate.
    pub fn cancel(&self, run_id: &str) -> Result<ActiveRun, RunnerError> {
        let mut guard = self.runs.lock().expect("run registry mutex poisoned");
        let run = guard
            .get_mut(run_id)
            .ok_or_else(|| RunnerError::RunNotFound(run_id.to_string()))?;

        if matches!(run.status, RunStatus::Pending | RunStatus::Running) {
            if let Some(tx) = &run.cancel_tx {
                let _ = tx.send(true);
            }
            run.status = RunStatus::Cancelled;
            run.finished_at = Some(Utc::now().to_rfc3339());
            run.message = Some("Cancelled by caller".to_string());
        }

        Ok(run.clone())
    }
}

/// Async subprocess runner for `python -m computepilot_worker --stdin-json`.
#[derive(Debug, Clone)]
pub struct SubprocessRunner {
    discovery: PythonDiscovery,
    registry: RunRegistry,
    default_timeout: Duration,
}

impl SubprocessRunner {
    /// Creates a runner with a fresh [`RunRegistry`] and a 300s default timeout.
    pub fn new(discovery: PythonDiscovery) -> Self {
        Self {
            discovery,
            registry: RunRegistry::new(),
            default_timeout: Duration::from_secs(300),
        }
    }

    /// Creates a runner sharing an existing [`RunRegistry`] and explicit default timeout.
    pub fn with_registry(
        discovery: PythonDiscovery,
        registry: RunRegistry,
        default_timeout: Duration,
    ) -> Self {
        Self {
            discovery,
            registry,
            default_timeout,
        }
    }

    /// Overrides the default execution timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.default_timeout = timeout;
        self
    }

    /// Returns the configured [`PythonDiscovery`].
    pub fn discovery(&self) -> &PythonDiscovery {
        &self.discovery
    }

    /// Returns the [`RunRegistry`] tracking active and completed runs.
    pub fn registry(&self) -> &RunRegistry {
        &self.registry
    }

    /// Checks GPU authorization policy before launching any GPU workload.
    pub fn check_authorization(
        &self,
        request: &WorkerRequest,
        plan: Option<&BenchmarkPlan>,
        policy: &PolicyConfig,
    ) -> Result<(), RunnerError> {
        let device = request
            .payload
            .get("device")
            .and_then(|v| v.as_str())
            .unwrap_or("auto")
            .trim();
        let device_lower = device.to_ascii_lowercase();
        let device_is_cuda = device_lower == "cuda" || device_lower.starts_with("cuda:");

        let plan_targets_gpu = plan.is_some_and(|p| {
            let tg = p.target_gpu.trim();
            !tg.is_empty() && !tg.eq_ignore_ascii_case("cpu") && !tg.eq_ignore_ascii_case("auto")
        });

        let payload_gpu_auth = request
            .payload
            .get("gpu_authorized")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let plan_gpu_auth = plan.is_some_and(|p| p.gpu_authorized);

        let gpu_requested = match request.action {
            WorkerAction::Probe => device_is_cuda,
            WorkerAction::Profile | WorkerAction::Benchmark | WorkerAction::Validate => {
                device_is_cuda
                    || (device_lower != "cpu"
                        && (plan_targets_gpu || payload_gpu_auth || plan_gpu_auth))
            }
        };

        if !gpu_requested {
            return Ok(());
        }

        let synthetic_plan;
        let effective_plan = match plan {
            Some(p) => p,
            None => {
                synthetic_plan = BenchmarkPlan {
                    plan_id: "unplanned-gpu-request".to_string(),
                    workload: WorkloadRef::Id("inline".to_string()),
                    target_gpu: if device_is_cuda {
                        device.to_string()
                    } else {
                        "cuda".to_string()
                    },
                    environment: EnvironmentKind::Local,
                    baseline_technique: "baseline".to_string(),
                    candidate_techniques: Vec::new(),
                    aa_noise_repeats: policy.default_aa_noise_repeats,
                    interleaved: policy.require_interleaved,
                    gpu_authorized: false,
                    budget: BudgetSpec {
                        max_duration_sec: policy.max_duration_sec.min(300.0),
                        max_cost_usd: 0.0,
                        planned_training_hours: 1.0,
                        expected_speedup_pct: 10.0,
                    },
                    created_at: Utc::now().to_rfc3339(),
                };
                &synthetic_plan
            }
        };

        let decision = PolicyEngine::check_gpu_authorization(effective_plan, policy);
        if decision.is_allowed() {
            Ok(())
        } else {
            let reason = PolicyEngine::redact_secrets(&decision.reasons.join("; "));
            Err(RunnerError::PolicyDenied(reason))
        }
    }

    /// Executes `request` against the Python worker and returns the raw [`WorkerResponse`].
    ///
    /// Enforces GPU authorization before spawn, applies hard timeout and cancellation,
    /// kills the child cleanly on timeout/cancel, and redacts secrets in outputs/errors.
    pub async fn execute_raw(
        &self,
        request: WorkerRequest,
        plan: Option<&BenchmarkPlan>,
        policy: &PolicyConfig,
        timeout: Option<Duration>,
        run_id: Option<&str>,
    ) -> Result<WorkerResponse, RunnerError> {
        self.check_authorization(&request, plan, policy)?;

        let effective_run_id = run_id
            .map(ToString::to_string)
            .or_else(|| {
                request
                    .payload
                    .get("run_id")
                    .and_then(|v| v.as_str())
                    .map(ToString::to_string)
            })
            .unwrap_or_else(|| format!("run-{}", Uuid::new_v4().simple()));

        let eff_timeout = timeout.unwrap_or(self.default_timeout);
        let mut cancel_rx =
            self.registry
                .register(&effective_run_id, &request.request_id, request.action);

        let mut outbound_request = request.clone();
        if outbound_request.action != WorkerAction::Probe
            && let Some(obj) = outbound_request.payload.as_object_mut()
        {
            let auth = plan.is_some_and(|p| p.gpu_authorized)
                && policy.allow_gpu_execution
                && !policy.force_device.eq_ignore_ascii_case("cpu")
                && !policy.name.eq_ignore_ascii_case("cpu-only");
            obj.insert("gpu_authorized".to_string(), serde_json::Value::Bool(auth));

            let dev_lower = obj
                .get("device")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .trim()
                .to_ascii_lowercase();
            if !auth && (dev_lower == "auto" || !obj.contains_key("device")) {
                // Force CPU execution whenever GPU execution is not authorized so "auto" cannot use CUDA.
                obj.insert(
                    "device".to_string(),
                    serde_json::Value::String("cpu".to_string()),
                );
            }

            if !obj.contains_key("max_duration_sec") {
                obj.insert(
                    "max_duration_sec".to_string(),
                    serde_json::json!(eff_timeout.as_secs_f64()),
                );
            }
            if !obj.contains_key("max_cost_usd")
                && let Some(p) = plan
            {
                obj.insert(
                    "max_cost_usd".to_string(),
                    serde_json::json!(p.budget.max_cost_usd),
                );
            }
        }
        let request_json = serde_json::to_string(&outbound_request).map_err(|e| {
            RunnerError::Serialization(PolicyEngine::redact_secrets(&e.to_string()))
        })?;

        let mut cmd = Command::new(self.discovery.python_executable());
        cmd.arg("-m")
            .arg("computepilot_worker")
            .arg("--stdin-json")
            .current_dir(self.discovery.repo_root())
            .env("PYTHONPATH", self.discovery.pythonpath())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(err) => {
                let reason = PolicyEngine::redact_secrets(&err.to_string());
                self.registry
                    .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
                return Err(RunnerError::SpawnFailed {
                    executable: self.discovery.python_executable().display().to_string(),
                    reason,
                });
            }
        };

        self.registry.set_running(&effective_run_id, child.id());
        debug!(
            run_id = %effective_run_id,
            action = %request.action,
            pid = ?child.id(),
            "Spawned computepilot_worker subprocess"
        );

        let mut stdout_pipe = child
            .stdout
            .take()
            .ok_or_else(|| RunnerError::Io("failed to capture child stdout".to_string()))?;
        let mut stderr_pipe = child
            .stderr
            .take()
            .ok_or_else(|| RunnerError::Io("failed to capture child stderr".to_string()))?;

        let stdout_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            let res = stdout_pipe.read_to_end(&mut buf).await;
            (buf, res)
        });
        let stderr_task = tokio::spawn(async move {
            let mut buf = Vec::new();
            let res = stderr_pipe.read_to_end(&mut buf).await;
            (buf, res)
        });

        if let Some(mut stdin) = child.stdin.take() {
            if let Err(err) = stdin.write_all(request_json.as_bytes()).await {
                let reason = PolicyEngine::redact_secrets(&err.to_string());
                let _ = child.kill().await;
                let _ = child.wait().await;
                self.registry
                    .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
                return Err(RunnerError::Io(reason));
            }
            let _ = stdin.write_all(b"\n").await;
            let _ = stdin.flush().await;
            drop(stdin);
        }

        enum WaitOutcome {
            Exited(std::io::Result<std::process::ExitStatus>),
            Cancelled,
            TimedOut,
        }

        let outcome = {
            tokio::select! {
                _ = wait_for_cancel(&mut cancel_rx) => WaitOutcome::Cancelled,
                timed = tokio::time::timeout(eff_timeout, child.wait()) => {
                    match timed {
                        Ok(res) => WaitOutcome::Exited(res),
                        Err(_) => WaitOutcome::TimedOut,
                    }
                }
            }
        };

        let exit_status = match outcome {
            WaitOutcome::Cancelled => {
                warn!(run_id = %effective_run_id, "Cancelling worker subprocess");
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                self.registry.complete(
                    &effective_run_id,
                    RunStatus::Cancelled,
                    Some("Cancelled by caller".to_string()),
                );
                return Err(RunnerError::Cancelled {
                    run_id: effective_run_id,
                });
            }
            WaitOutcome::TimedOut => {
                warn!(run_id = %effective_run_id, timeout_sec = eff_timeout.as_secs(), "Worker subprocess timed out; killing child");
                let _ = child.kill().await;
                let _ = child.wait().await;
                stdout_task.abort();
                stderr_task.abort();
                let timeout_sec = eff_timeout.as_secs();
                self.registry.complete(
                    &effective_run_id,
                    RunStatus::Failed,
                    Some(format!("Timed out after {timeout_sec}s")),
                );
                return Err(RunnerError::Timeout {
                    run_id: effective_run_id,
                    timeout_sec,
                });
            }
            WaitOutcome::Exited(wait_res) => wait_res.map_err(|e| {
                let reason = PolicyEngine::redact_secrets(&e.to_string());
                self.registry
                    .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
                RunnerError::Io(reason)
            })?,
        };

        let (raw_stdout_bytes, stdout_res) = stdout_task
            .await
            .map_err(|e| RunnerError::Io(format!("stdout reader task failed: {e}")))?;
        let (raw_stderr_bytes, stderr_res) = stderr_task
            .await
            .map_err(|e| RunnerError::Io(format!("stderr reader task failed: {e}")))?;

        if let Err(e) = stdout_res {
            let reason = PolicyEngine::redact_secrets(&e.to_string());
            self.registry
                .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
            return Err(RunnerError::Io(reason));
        }
        if let Err(e) = stderr_res {
            let reason = PolicyEngine::redact_secrets(&e.to_string());
            self.registry
                .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
            return Err(RunnerError::Io(reason));
        }

        let stdout_redacted =
            PolicyEngine::redact_secrets(&String::from_utf8_lossy(&raw_stdout_bytes));
        let stderr_redacted =
            PolicyEngine::redact_secrets(&String::from_utf8_lossy(&raw_stderr_bytes));

        let trimmed = stdout_redacted.trim();
        if trimmed.is_empty() {
            self.registry.complete(
                &effective_run_id,
                RunStatus::Failed,
                Some(stderr_redacted.clone()),
            );
            return Err(RunnerError::ProcessFailed {
                run_id: effective_run_id,
                exit_code: exit_status.code(),
                stderr: stderr_redacted,
            });
        }

        let json_line = trimmed
            .lines()
            .rfind(|l| !l.trim().is_empty())
            .unwrap_or(trimmed);
        let mut resp: WorkerResponse = match serde_json::from_str(json_line) {
            Ok(parsed) => parsed,
            Err(err) => {
                if !exit_status.success() {
                    self.registry.complete(
                        &effective_run_id,
                        RunStatus::Failed,
                        Some(stderr_redacted.clone()),
                    );
                    return Err(RunnerError::ProcessFailed {
                        run_id: effective_run_id,
                        exit_code: exit_status.code(),
                        stderr: stderr_redacted,
                    });
                }
                let reason = PolicyEngine::redact_secrets(&err.to_string());
                self.registry
                    .complete(&effective_run_id, RunStatus::Failed, Some(reason.clone()));
                return Err(RunnerError::InvalidResponse {
                    run_id: effective_run_id,
                    reason,
                    raw_stdout: stdout_redacted,
                });
            }
        };

        if let Some(err_detail) = resp.error.as_mut() {
            err_detail.message = PolicyEngine::redact_secrets(&err_detail.message);
        }

        if resp.ok {
            self.registry
                .complete(&effective_run_id, RunStatus::Completed, None);
        } else {
            let msg = resp
                .error
                .as_ref()
                .map(|e| format!("{}: {}", e.code, e.message))
                .or({
                    if stderr_redacted.is_empty() {
                        None
                    } else {
                        Some(stderr_redacted)
                    }
                });
            self.registry
                .complete(&effective_run_id, RunStatus::Failed, msg);
        }

        Ok(resp)
    }

    /// Executes `request` and unwraps `result`, returning [`RunnerError::WorkerError`] if `ok == false`.
    pub async fn execute(
        &self,
        request: WorkerRequest,
        plan: Option<&BenchmarkPlan>,
        policy: &PolicyConfig,
        timeout: Option<Duration>,
        run_id: Option<&str>,
    ) -> Result<serde_json::Value, RunnerError> {
        let resp = self
            .execute_raw(request, plan, policy, timeout, run_id)
            .await?;
        let req_id = resp.request_id.clone();
        resp.into_result()
            .map_err(|e: WorkerErrorDetail| RunnerError::WorkerError {
                request_id: req_id,
                code: e.code,
                message: PolicyEngine::redact_secrets(&e.message),
            })
    }

    /// Executes a read-only `probe` request and parses the typed [`ProbeResult`].
    pub async fn probe(&self) -> Result<ProbeResult, RunnerError> {
        let policy = PolicyConfig::default();
        let val = self
            .execute(WorkerRequest::probe(), None, &policy, None, None)
            .await?;
        serde_json::from_value(val).map_err(|e| RunnerError::InvalidResponse {
            run_id: "probe".to_string(),
            reason: e.to_string(),
            raw_stdout: String::new(),
        })
    }
}

async fn wait_for_cancel(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    std::future::pending::<()>().await
}
