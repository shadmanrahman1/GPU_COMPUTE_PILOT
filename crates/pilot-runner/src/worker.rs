//! Python interpreter discovery and JSON stdin/stdout worker protocol types.

use serde::{Deserialize, Serialize};
use std::env;
use std::fmt;
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Default cached ComputePilot virtualenv Python path relative to the home directory.
pub const DEFAULT_CACHE_PYTHON: &str = ".cache/computepilot-venv/bin/python";

/// Origin of the resolved Python interpreter path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PythonResolutionSource {
    EnvVar,
    RepoVenv,
    CacheVenv,
    SystemFallback,
}

/// Resolved Python interpreter and `PYTHONPATH` environment for launching `computepilot_worker`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonDiscovery {
    pub python_executable: PathBuf,
    pub pythonpath: String,
    pub repo_root: PathBuf,
    pub source: PythonResolutionSource,
}

impl PythonDiscovery {
    /// Discovers the Python interpreter for `repo_root` in priority order:
    /// 1. `COMPUTEPILOT_PYTHON` environment variable
    /// 2. `<repo>/.venv/bin/python`
    /// 3. `$HOME/.cache/computepilot-venv/bin/python`
    /// 4. `python3`
    ///
    /// Also builds `PYTHONPATH` with `<repo>/python:<repo>` prepended.
    pub fn discover(repo_root: impl AsRef<Path>) -> Self {
        let env_val = env::var("COMPUTEPILOT_PYTHON").ok();
        let existing_pp = env::var_os("PYTHONPATH");
        let cache_python = env::home_dir().map(|home| home.join(DEFAULT_CACHE_PYTHON));
        Self::discover_with_inputs(
            repo_root,
            env_val.as_deref(),
            cache_python.as_deref().unwrap_or_else(|| Path::new("")),
            existing_pp.as_deref(),
        )
    }

    /// Deterministic discovery helper allowing explicit overrides in tests without mutating env.
    pub fn discover_with_inputs(
        repo_root: impl AsRef<Path>,
        env_python: Option<&str>,
        cache_python: &Path,
        existing_pythonpath: Option<&std::ffi::OsStr>,
    ) -> Self {
        let repo = repo_root.as_ref().to_path_buf();
        let (python_executable, source) = if let Some(raw) = env_python
            && !raw.trim().is_empty()
        {
            (PathBuf::from(raw.trim()), PythonResolutionSource::EnvVar)
        } else {
            let repo_venv = repo.join(".venv").join("bin").join("python");
            if repo_venv.is_file() {
                (repo_venv, PythonResolutionSource::RepoVenv)
            } else if cache_python.is_file() {
                (
                    cache_python.to_path_buf(),
                    PythonResolutionSource::CacheVenv,
                )
            } else {
                (
                    PathBuf::from("python3"),
                    PythonResolutionSource::SystemFallback,
                )
            }
        };

        let pythonpath = build_pythonpath(&repo, existing_pythonpath);

        Self {
            python_executable,
            pythonpath,
            repo_root: repo,
            source,
        }
    }

    /// Returns the resolved Python interpreter path.
    pub fn python_executable(&self) -> &Path {
        &self.python_executable
    }

    /// Returns the `PYTHONPATH` string containing `<repo>/python:<repo>`.
    pub fn pythonpath(&self) -> &str {
        &self.pythonpath
    }

    /// Returns the repository root configured for this worker discovery.
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }
}

fn build_pythonpath(repo_root: &Path, existing: Option<&std::ffi::OsStr>) -> String {
    let mut entries = vec![repo_root.join("python"), repo_root.to_path_buf()];
    if let Some(raw_existing) = existing {
        for p in env::split_paths(raw_existing) {
            if !p.as_os_str().is_empty() && !entries.contains(&p) {
                entries.push(p);
            }
        }
    }
    env::join_paths(&entries)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| {
            format!(
                "{}:{}",
                repo_root.join("python").display(),
                repo_root.display()
            )
        })
}

/// Supported worker actions matching `python/computepilot_worker/protocol.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerAction {
    Probe,
    Profile,
    Benchmark,
    Validate,
}

impl fmt::Display for WorkerAction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Probe => write!(f, "probe"),
            Self::Profile => write!(f, "profile"),
            Self::Benchmark => write!(f, "benchmark"),
            Self::Validate => write!(f, "validate"),
        }
    }
}

/// JSON request envelope matching `RequestEnvelope` in `protocol.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerRequest {
    pub request_id: String,
    pub action: WorkerAction,
    #[serde(default)]
    pub payload: serde_json::Value,
}

impl WorkerRequest {
    /// Creates a new request with a generated UUIDv4 `request_id`.
    pub fn new(action: WorkerAction, payload: serde_json::Value) -> Self {
        Self {
            request_id: format!("req-{}", Uuid::new_v4().simple()),
            action,
            payload,
        }
    }

    /// Creates a new request with an explicit `request_id`.
    pub fn with_id(
        request_id: impl Into<String>,
        action: WorkerAction,
        payload: serde_json::Value,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            action,
            payload,
        }
    }

    /// Creates a `probe` request with an empty object payload.
    pub fn probe() -> Self {
        Self::new(WorkerAction::Probe, serde_json::json!({}))
    }
}

/// Structured worker error matching `ErrorDetail` in `protocol.py`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerErrorDetail {
    pub code: String,
    pub message: String,
}

/// JSON response envelope matching `ResponseEnvelope` in `protocol.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub request_id: String,
    pub ok: bool,
    #[serde(default)]
    pub result: Option<serde_json::Value>,
    #[serde(default)]
    pub error: Option<WorkerErrorDetail>,
}

impl WorkerResponse {
    /// Extracts the `result` payload if `ok == true`, or returns the `WorkerErrorDetail`.
    pub fn into_result(self) -> Result<serde_json::Value, WorkerErrorDetail> {
        if self.ok {
            Ok(self.result.unwrap_or(serde_json::Value::Null))
        } else {
            Err(self.error.unwrap_or(WorkerErrorDetail {
                code: "UNKNOWN_ERROR".to_string(),
                message: "Worker returned ok=false without error details".to_string(),
            }))
        }
    }
}

/// Typed result payload returned by `action = "probe"`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeResult {
    pub python_version: String,
    pub platform: String,
    pub torch_version: String,
    pub cuda_available: bool,
    pub cuda_device_count: u32,
    #[serde(default)]
    pub cuda_device_name: Option<String>,
    pub cpu_count: usize,
    #[serde(default)]
    pub supported_techniques: Vec<String>,
}
