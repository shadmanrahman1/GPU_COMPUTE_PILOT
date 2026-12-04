//! End-to-end integration tests for the `computepilot` CLI and live RMCP stdio server.

use pilot_core::{EvidenceRecord, EvidenceStatus};
use pilot_knowledge::compute_evidence_sha256;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use tempfile::TempDir;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_computepilot")
}

fn run_cli(db_path: &Path, args: &[&str]) -> std::process::Output {
    Command::new(bin_path())
        .current_dir(repo_root())
        .arg("--db")
        .arg(db_path)
        .args(args)
        .output()
        .expect("spawn computepilot binary")
}

fn run_cli_json(db_path: &Path, args: &[&str]) -> Value {
    let mut full_args = vec!["--json"];
    full_args.extend_from_slice(args);
    let out = run_cli(db_path, &full_args);
    assert!(
        out.status.success(),
        "command `computepilot {:?}` failed (status={:?}):\nstdout: {}\nstderr: {}",
        full_args,
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str(&stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON from `computepilot {:?}`: {e}\nstdout:\n{stdout}",
            full_args
        )
    })
}

#[test]
fn cli_diagnostics_detect_inspect_recommend_and_setup() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("knowledge.sqlite");

    // 1. --version
    let ver = Command::new(bin_path()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    let ver_str = String::from_utf8_lossy(&ver.stdout);
    assert!(
        ver_str.contains("computepilot"),
        "unexpected version output: {ver_str}"
    );

    // 2. doctor --json
    let doc = run_cli_json(&db, &["doctor"]);
    assert_eq!(doc["python_probe_ok"], Value::Bool(true));
    assert_eq!(doc["sqlite_ok"], Value::Bool(true));
    assert_eq!(doc["skills_present"], Value::Bool(true));
    assert_eq!(doc["policies_present"], Value::Bool(true));
    assert_eq!(doc["gpu_authorized_by_default"], Value::Bool(false));

    // 3. detect --json
    let det = run_cli_json(&db, &["detect"]);
    assert!(
        det["snapshot"]["environment_fingerprint"]
            .as_str()
            .is_some()
    );
    assert!(det["resolved_profile"]["architecture"].as_str().is_some());

    // 4. inspect examples/vanilla-ddpm --json
    let insp = run_cli_json(&db, &["inspect", "examples/vanilla-ddpm"]);
    assert!(insp["files_scanned"].as_u64().unwrap_or(0) >= 1);
    let frameworks = insp["detected_frameworks"].as_array().unwrap();
    assert!(frameworks.iter().any(|v| v == "pytorch"));

    // 5. recommend --target T4 --json
    let rec = run_cli_json(&db, &["recommend", "--target", "T4"]);
    assert_eq!(rec["hardware_architecture"], json!("turing"));
    let excluded = rec["excluded"].as_array().unwrap();
    assert!(
        excluded
            .iter()
            .any(|e| e["technique"] == "bf16_tensor_core"),
        "expected bf16_tensor_core excluded on T4, got: {excluded:?}"
    );
    let recs = rec["recommendations"].as_array().unwrap();
    assert!(!recs.is_empty());
    for item in recs {
        assert_eq!(
            item["measured_speedup"],
            Value::Null,
            "measured_speedup must be null before benchmarking"
        );
    }

    // 6. setup --agent codex --dry-run
    let setup_out_path = tmp.path().join("codex.toml");
    let setup_dry = run_cli_json(
        &db,
        &[
            "setup",
            "--agent",
            "codex",
            "--output",
            setup_out_path.to_str().unwrap(),
            "--dry-run",
        ],
    );
    assert_eq!(setup_dry["dry_run"], Value::Bool(true));
    assert!(!setup_out_path.exists());
    assert!(
        setup_dry["config"]
            .as_str()
            .unwrap()
            .contains("COMPUTEPILOT_AUTHORIZE_GPU = \"false\"")
    );
}

#[test]
fn cli_full_cpu_pipeline_and_gpu_default_deny() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("pipeline.sqlite");
    let plan_path = tmp.path().join("cpu_plan.json");

    // 1. Plan on CPU with dataloader_prefetch
    let planned = run_cli_json(
        &db,
        &[
            "plan",
            "--workload",
            "benchmarks/synthetic/workload.toml",
            "--target",
            "cpu",
            "--techniques",
            "dataloader_prefetch",
            "--output",
            plan_path.to_str().unwrap(),
        ],
    );
    assert_eq!(planned["plan"]["gpu_authorized"], Value::Bool(false));
    assert!(plan_path.is_file());

    // 2. Benchmark baseline
    let base = run_cli_json(
        &db,
        &[
            "benchmark",
            "--plan",
            plan_path.to_str().unwrap(),
            "--mode",
            "baseline",
        ],
    );
    let baseline_id = base["run"]["run_id"].as_str().unwrap().to_string();

    // 3. Benchmark aa_noise
    let aa = run_cli_json(
        &db,
        &[
            "benchmark",
            "--plan",
            plan_path.to_str().unwrap(),
            "--mode",
            "aa_noise",
        ],
    );
    let aa_cv = aa["aa_noise"]["aa_noise_cv_pct"].as_f64().unwrap();
    let aa_cv_str = format!("{aa_cv:.6}");

    // 4. Benchmark candidate (dataloader_prefetch)
    let cand = run_cli_json(
        &db,
        &[
            "benchmark",
            "--plan",
            plan_path.to_str().unwrap(),
            "--mode",
            "candidate",
            "--technique",
            "dataloader_prefetch",
            "--aa-noise-cv-pct",
            &aa_cv_str,
        ],
    );
    let candidate_id = cand["run"]["run_id"].as_str().unwrap().to_string();

    // 5. Validate candidate
    let val = run_cli_json(
        &db,
        &[
            "validate",
            "--run",
            &candidate_id,
            "--baseline",
            &baseline_id,
            "--plan",
            plan_path.to_str().unwrap(),
            "--g3-steps",
            "3",
            "--aa-noise-cv-pct",
            &aa_cv_str,
        ],
    );
    assert_eq!(val["run_id"], json!(candidate_id));
    assert_eq!(val["gates"].as_array().unwrap().len(), 6);

    // 6. Compare runs
    let cmp = run_cli_json(
        &db,
        &[
            "compare",
            &baseline_id,
            &candidate_id,
            "--aa-noise-cv-pct",
            &aa_cv_str,
        ],
    );
    assert_eq!(cmp["baseline_run_id"], json!(baseline_id));
    assert_eq!(cmp["candidate_run_id"], json!(candidate_id));

    // 7. Report in markdown
    let report_out = run_cli(
        &db,
        &[
            "report",
            "--run",
            &candidate_id,
            "--baseline",
            &baseline_id,
            "--format",
            "markdown",
            "--aa-noise-cv-pct",
            &aa_cv_str,
        ],
    );
    assert!(report_out.status.success());
    let md = String::from_utf8_lossy(&report_out.stdout);
    assert!(md.contains("# ComputePilot Benchmark Report"));
    assert!(md.contains("## Validation (G0..G5)"));

    // 8. Record & search knowledge
    let _rec = run_cli_json(
        &db,
        &[
            "knowledge",
            "record",
            "--workload",
            "synthetic-tensor",
            "--gpu-architecture",
            "cpu",
            "--gpu-model",
            "CPU",
            "--precision",
            "fp32",
            "--technique",
            "dataloader_prefetch",
            "--status",
            "provisional",
            "--baseline-run",
            &baseline_id,
            "--candidate-run",
            &candidate_id,
        ],
    );
    let search = run_cli_json(&db, &["knowledge", "search", "dataloader_prefetch"]);
    assert_eq!(search["count"], json!(1));

    // 9. Export Colab bundle (offline, no cloud calls) and verify Import SHA-256 enforcement
    let bundle_dir = tmp.path().join("colab_bundle");
    let exp = run_cli_json(
        &db,
        &[
            "export",
            "--target",
            "colab",
            "--plan",
            plan_path.to_str().unwrap(),
            "--out",
            bundle_dir.to_str().unwrap(),
        ],
    );
    assert_eq!(exp["target"], json!("colab"));
    assert!(bundle_dir.join("computepilot_colab.ipynb").is_file());
    assert!(bundle_dir.join("run_benchmark.py").is_file());

    // Signed external evidence.json matching canonical 12-field SHA-256 (Python & Rust shared contract)
    // imports cleanly, while tampered content fails verification.
    let mut ev_rec = EvidenceRecord {
        evidence_id: "ev-colab-import-1".to_string(),
        workload: "synthetic-tensor".to_string(),
        gpu_architecture: "turing".to_string(),
        gpu_model: "Tesla T4".to_string(),
        precision: "fp16".to_string(),
        technique: "fp16_amp".to_string(),
        status: EvidenceStatus::Validated,
        baseline_run_id: baseline_id.clone(),
        candidate_run_id: candidate_id.clone(),
        source_commit: "colab-export".to_string(),
        environment_fingerprint: "a3b2c1d0e4f567890123456789abcdef0123456789abcdef0123456789abcdef"
            .to_string(),
        speedup: Some(1.25),
        quality_gate: BTreeMap::from([
            ("g1_forward_rel_l2".to_string(), json!(1e-06)),
            ("overall_status".to_string(), json!("accepted")),
        ]),
        content_sha256: String::new(),
        created_at: "2026-12-04T12:00:00Z".to_string(),
    };
    ev_rec.content_sha256 = compute_evidence_sha256(&ev_rec).unwrap();
    let mut py_ev: serde_json::Map<String, Value> = match serde_json::to_value(&ev_rec).unwrap() {
        Value::Object(map) => map,
        _ => unreachable!(),
    };

    let valid_ev_path = tmp.path().join("evidence_valid.json");
    fs::write(
        &valid_ev_path,
        serde_json::to_string_pretty(&py_ev).unwrap(),
    )
    .unwrap();
    let imported = run_cli_json(
        &db,
        &["import", "--evidence", valid_ev_path.to_str().unwrap()],
    );
    assert_eq!(imported["integrity"]["valid"], Value::Bool(true));

    py_ev.insert("speedup".into(), json!(999.0));
    let tampered_ev_path = tmp.path().join("evidence_tampered.json");
    fs::write(
        &tampered_ev_path,
        serde_json::to_string_pretty(&py_ev).unwrap(),
    )
    .unwrap();
    let tampered_out = run_cli(
        &db,
        &["import", "--evidence", tampered_ev_path.to_str().unwrap()],
    );
    assert!(
        !tampered_out.status.success(),
        "tampered evidence must be rejected"
    );

    // 10. GPU default-deny enforcement: CUDA plan without --authorize-gpu fails cleanly
    let cuda_plan_path = tmp.path().join("cuda_plan.json");
    let cuda_plan = run_cli_json(
        &db,
        &[
            "plan",
            "--workload",
            "benchmarks/synthetic/workload.toml",
            "--target",
            "cuda",
            "--output",
            cuda_plan_path.to_str().unwrap(),
        ],
    );
    assert_eq!(cuda_plan["plan"]["gpu_authorized"], Value::Bool(false));

    let denied = run_cli(
        &db,
        &[
            "benchmark",
            "--plan",
            cuda_plan_path.to_str().unwrap(),
            "--mode",
            "baseline",
        ],
    );
    assert!(
        !denied.status.success(),
        "CUDA execution without --authorize-gpu must be denied"
    );
    let err_txt = String::from_utf8_lossy(&denied.stderr);
    assert!(
        err_txt.contains("denied") || err_txt.contains("gpu_authorized"),
        "unexpected denial stderr: {err_txt}"
    );
}

#[test]
fn live_mcp_stdio_jsonrpc_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("mcp.sqlite");

    let mut child = Command::new(bin_path())
        .current_dir(repo_root())
        .arg("--db")
        .arg(&db)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn computepilot mcp");

    let mut stdin = child.stdin.take().expect("mcp stdin");
    let stdout = child.stdout.take().expect("mcp stdout");
    let mut reader = BufReader::new(stdout);

    let send = |stdin: &mut std::process::ChildStdin, msg: &Value| {
        let line = serde_json::to_string(msg).unwrap();
        writeln!(stdin, "{line}").unwrap();
        stdin.flush().unwrap();
    };

    let read_response = |reader: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        loop {
            line.clear();
            let n = reader.read_line(&mut line).expect("read mcp stdout line");
            assert!(n > 0, "unexpected EOF from MCP server stdout");
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                return serde_json::from_str(trimmed).unwrap_or_else(|e| {
                    panic!("invalid JSON-RPC line on stdout: {e}\nline: {trimmed}")
                });
            }
        }
    };

    // 1. initialize
    send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "e2e-harness", "version": "0.1.0" }
            }
        }),
    );
    let init_resp = read_response(&mut reader);
    assert_eq!(init_resp["id"], json!(1));
    assert_eq!(
        init_resp["result"]["serverInfo"]["name"],
        json!("computepilot")
    );

    // 2. notifications/initialized
    send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
    );

    // 3. tools/list
    send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    let list_resp = read_response(&mut reader);
    assert_eq!(list_resp["id"], json!(2));
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 9, "expected exactly 9 consolidated tools");
    let tool_names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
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
        assert!(
            tool_names.contains(&expected),
            "missing MCP tool {expected}"
        );
    }
    assert!(
        !tool_names
            .iter()
            .any(|n| n.contains("shell") || n.contains("bash") || n.contains("exec")),
        "MCP surface must expose zero shell execution tools"
    );

    // 4. tools/call -> detect_environment
    send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "detect_environment",
                "arguments": { "target_gpu": "T4" }
            }
        }),
    );
    let det_resp = read_response(&mut reader);
    assert_eq!(det_resp["id"], json!(3));
    assert!(det_resp["error"].is_null(), "unexpected error: {det_resp}");
    assert_ne!(det_resp["result"]["isError"], json!(true));
    assert_eq!(
        det_resp["result"]["structuredContent"]["resolved_profile"]["architecture"],
        json!("turing")
    );

    // 5. tools/call -> inspect_project
    send(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_project",
                "arguments": {
                    "path": repo_root().join("examples/vanilla-ddpm").display().to_string()
                }
            }
        }),
    );
    let insp_resp = read_response(&mut reader);
    assert_eq!(insp_resp["id"], json!(4));
    assert!(
        insp_resp["error"].is_null(),
        "unexpected error: {insp_resp}"
    );
    assert_ne!(insp_resp["result"]["isError"], json!(true));
    assert!(
        insp_resp["result"]["structuredContent"]["report"]["files_scanned"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );

    // Close stdin cleanly and ensure server exits without hanging.
    drop(stdin);
    let status = child.wait().expect("wait for mcp server exit");
    assert!(status.success(), "mcp server exited with {status:?}");
}

#[test]
fn cli_modal_export_guards_and_full_budget_and_validate_aa_binding() {
    let tmp = TempDir::new().unwrap();
    let db = tmp.path().join("guards.sqlite");
    let plan_path = tmp.path().join("plan.json");

    let _planned = run_cli_json(
        &db,
        &[
            "plan",
            "--workload",
            "benchmarks/synthetic/workload.toml",
            "--target",
            "cpu",
            "--techniques",
            "channels_last",
            "--output",
            plan_path.to_str().unwrap(),
        ],
    );

    // 1. Modal export refuses protected directory
    let protected_out = repo_root().join("eval").join("blocked_modal_bundle");
    let modal_prot = run_cli(
        &db,
        &[
            "export",
            "--target",
            "modal",
            "--plan",
            plan_path.to_str().unwrap(),
            "--out",
            protected_out.to_str().unwrap(),
        ],
    );
    assert!(!modal_prot.status.success());

    // 2. Modal export refuses secret pattern in plan JSON before writing plan.json
    let mut secret_plan: Value =
        serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    secret_plan["workload"]["description"] = json!("sk-abcdefghijklmnopqrstuvwxyz123456");
    let secret_plan_path = tmp.path().join("secret_plan.json");
    fs::write(
        &secret_plan_path,
        serde_json::to_string_pretty(&secret_plan).unwrap(),
    )
    .unwrap();
    let modal_out = tmp.path().join("modal_secret_out");
    let modal_sec = run_cli(
        &db,
        &[
            "export",
            "--target",
            "modal",
            "--plan",
            secret_plan_path.to_str().unwrap(),
            "--out",
            modal_out.to_str().unwrap(),
        ],
    );
    assert!(!modal_sec.status.success());
    assert!(!modal_out.join("plan.json").exists());

    // 3. validate without stored AaNoise run ignores caller-supplied --aa-noise-cv-pct -> G5 NotEvaluated
    let base = run_cli_json(
        &db,
        &[
            "benchmark",
            "--plan",
            plan_path.to_str().unwrap(),
            "--mode",
            "baseline",
        ],
    );
    let cand = run_cli_json(
        &db,
        &[
            "benchmark",
            "--plan",
            plan_path.to_str().unwrap(),
            "--mode",
            "candidate",
            "--technique",
            "channels_last",
            "--aa-noise-cv-pct",
            "0.5",
        ],
    );
    let val = run_cli_json(
        &db,
        &[
            "validate",
            "--run",
            cand["run"]["run_id"].as_str().unwrap(),
            "--baseline",
            base["run"]["run_id"].as_str().unwrap(),
            "--plan",
            plan_path.to_str().unwrap(),
            "--g3-steps",
            "2",
            "--aa-noise-cv-pct",
            "0.5",
        ],
    );
    let g5 = val["gates"]
        .as_array()
        .unwrap()
        .iter()
        .find(|g| g["gate"] == "G5")
        .unwrap();
    assert_eq!(g5["status"], json!("not_evaluated"));
    assert_ne!(val["overall_status"], json!("accepted"));

    // 4. benchmark --mode full aborts cleanly when max_duration_sec is exhausted
    let mut tiny_plan: Value =
        serde_json::from_str(&fs::read_to_string(&plan_path).unwrap()).unwrap();
    tiny_plan["budget"]["max_duration_sec"] = json!(0.05);
    let tiny_plan_path = tmp.path().join("tiny_plan.json");
    fs::write(
        &tiny_plan_path,
        serde_json::to_string_pretty(&tiny_plan).unwrap(),
    )
    .unwrap();
    let full_timeout = run_cli(
        &db,
        &[
            "benchmark",
            "--plan",
            tiny_plan_path.to_str().unwrap(),
            "--mode",
            "full",
        ],
    );
    assert!(!full_timeout.status.success());
}
