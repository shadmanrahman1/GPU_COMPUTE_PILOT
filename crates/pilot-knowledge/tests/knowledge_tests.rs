use pilot_core::{
    BenchmarkMetrics, BenchmarkRole, EvidenceRecord, EvidenceStatus, GateId, GateResult,
    GateStatus, GpuTelemetry, RunStatus, ValidationReport, ValidationVerdict,
};
use pilot_knowledge::{KnowledgeError, KnowledgeStore};
use std::collections::BTreeMap;
use tempfile::tempdir;

fn sample_metrics(run_id: &str, plan_id: &str, technique: &str) -> BenchmarkMetrics {
    BenchmarkMetrics {
        run_id: run_id.to_string(),
        plan_id: plan_id.to_string(),
        role: BenchmarkRole::Candidate,
        technique: technique.to_string(),
        status: RunStatus::Completed,
        step_latency_median_ms: 42.5,
        step_latency_p95_ms: 48.0,
        samples_per_sec: 188.2,
        wall_clock_sec: 12.4,
        compile_time_sec: 3.1,
        peak_vram_allocated_mb: Some(4096.0),
        peak_vram_reserved_mb: Some(4608.0),
        aa_noise_cv_pct: Some(1.2),
        gpu_telemetry: GpuTelemetry {
            utilization_pct: Some(96.0),
            temperature_c: Some(67.0),
            power_w: Some(68.5),
            clock_sm_mhz_start: Some(2040.0),
            clock_sm_mhz_end: Some(2025.0),
        },
        profiler_summary: None,
    }
}

fn sample_evidence(
    id: &str,
    workload: &str,
    arch: &str,
    fp: &str,
    technique: &str,
) -> EvidenceRecord {
    let mut quality_gate = BTreeMap::new();
    quality_gate.insert("g1_loss_drift_pct".to_string(), serde_json::json!(0.15));
    EvidenceRecord {
        evidence_id: id.to_string(),
        workload: workload.to_string(),
        gpu_architecture: arch.to_string(),
        gpu_model: "NVIDIA L4".to_string(),
        precision: "bf16".to_string(),
        technique: technique.to_string(),
        status: EvidenceStatus::Validated,
        baseline_run_id: "run-base".to_string(),
        candidate_run_id: "run-cand".to_string(),
        source_commit: "abc123def".to_string(),
        environment_fingerprint: fp.to_string(),
        speedup: Some(1.42),
        quality_gate,
        content_sha256: String::new(),
        created_at: "2026-12-04T01:00:00Z".to_string(),
    }
}

#[test]
fn knowledge_store_runs_validations_evidence_fts_invalidation_and_integrity() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("knowledge.db");
    let store = KnowledgeStore::open(&db_path).unwrap();

    // Runs CRUD
    let m1 = sample_metrics("run-1", "plan-1", "eager_fp32");
    let m2 = sample_metrics("run-2", "plan-1", "bf16_tensor_core");
    store.save_run(&m1, "fp-a", "commit1").unwrap();
    store.save_run(&m2, "fp-a", "commit1").unwrap();
    assert_eq!(
        store.get_run("run-2").unwrap().unwrap().metrics.technique,
        "bf16_tensor_core"
    );
    assert_eq!(store.list_runs(Some("plan-1"), 10).unwrap().len(), 2);

    // Validations CRUD
    let val = ValidationReport {
        run_id: "run-2".to_string(),
        baseline_run_id: "run-1".to_string(),
        gates: vec![GateResult {
            gate: GateId::G0,
            status: GateStatus::Pass,
            metrics: BTreeMap::new(),
            message: "No NaN/Inf detected".to_string(),
        }],
        overall_status: ValidationVerdict::Accepted,
        measured_speedup: Some(1.42),
    };
    store.save_validation(&val).unwrap();
    assert_eq!(
        store
            .get_validation("run-2")
            .unwrap()
            .unwrap()
            .report
            .overall_status,
        ValidationVerdict::Accepted
    );

    // Evidence + immutability
    let ev1 = store
        .record_evidence(
            &sample_evidence("ev-1", "monai_unet_3d", "ada", "fp-a", "torch.compile"),
            Some("Verified 3D UNet Inductor fusion"),
        )
        .unwrap();
    assert_eq!(ev1.content_sha256.len(), 64);

    let dup_err = store.record_evidence(&ev1, None).unwrap_err();
    assert!(matches!(dup_err, KnowledgeError::ImmutableEvidence(_)));

    let _ev2 = store
        .record_evidence(
            &sample_evidence("ev-2", "vanilla_ddpm", "turing", "fp-b", "amp_fp16"),
            Some("Turing FP16 AMP speedup"),
        )
        .unwrap();

    // FTS5 search + filters
    let fts_hits = store
        .search_knowledge(Some("torch.compile"), Some("ada"), None, None, 10)
        .unwrap();
    assert_eq!(fts_hits.len(), 1);
    assert_eq!(fts_hits[0].evidence_id, "ev-1");

    // Integrity verification before invalidation
    let check1 = store.verify_integrity("ev-1").unwrap();
    assert!(check1.valid, "{}", check1.message);

    // Invalidate stale records not matching "fp-a"
    let invalidated_count = store.invalidate_stale("fp-a").unwrap();
    assert_eq!(invalidated_count, 1);

    let stale_hits = store
        .search_knowledge(None, None, None, Some(EvidenceStatus::Invalidated), 10)
        .unwrap();
    assert_eq!(stale_hits.len(), 1);
    assert_eq!(stale_hits[0].evidence_id, "ev-2");

    // Cryptographic payload hash remains intact after lifecycle invalidation
    let check2 = store.verify_integrity("ev-2").unwrap();
    assert!(check2.valid, "{}", check2.message);
    assert_eq!(check2.status, EvidenceStatus::Invalidated);
}

#[test]
fn knowledge_store_in_memory_and_workload_invalidation() {
    let store = KnowledgeStore::open_in_memory().unwrap();
    store
        .record_evidence(
            &sample_evidence(
                "ev-a",
                "monai_unet_3d",
                "ampere",
                "fp-old",
                "bf16_tensor_core",
            ),
            None,
        )
        .unwrap();
    store
        .record_evidence(
            &sample_evidence("ev-b", "vanilla_ddpm", "ampere", "fp-old", "amp_fp16"),
            None,
        )
        .unwrap();

    let count = store
        .invalidate_stale_for_workload("monai_unet_3d", "fp-new")
        .unwrap();
    assert_eq!(count, 1);

    let valid_ddpm = store
        .search_knowledge(
            None,
            None,
            Some("vanilla_ddpm"),
            Some(EvidenceStatus::Validated),
            10,
        )
        .unwrap();
    assert_eq!(valid_ddpm.len(), 1);
}

#[test]
fn knowledge_store_open_guards_immutable_runs_secret_redaction_and_shared_digest() {
    use pilot_knowledge::compute_evidence_sha256;

    let dir = tempdir().unwrap();
    // KnowledgeStore::open blocks protected paths (e.g. policies/** or Track_A)
    let blocked_db = dir.path().join("policies").join("knowledge.db");
    let blocked_err = KnowledgeStore::open(&blocked_db).err().unwrap();
    assert!(matches!(blocked_err, KnowledgeError::PolicyDenied(_)));

    let store = KnowledgeStore::open_in_memory().unwrap();

    // save_run is immutable; duplicate run_id returns ImmutableRun; update_run_status transitions status
    let mut run_m = sample_metrics("run-immut-1", "plan-immut", "channels_last");
    run_m.status = RunStatus::Running;
    store.save_run(&run_m, "fp-1", "commit-1").unwrap();
    let dup_run = store.save_run(&run_m, "fp-1", "commit-1").unwrap_err();
    assert!(matches!(dup_run, KnowledgeError::ImmutableRun(_)));

    store
        .update_run_status("run-immut-1", RunStatus::Completed)
        .unwrap();
    let updated = store.get_run("run-immut-1").unwrap().unwrap();
    assert_eq!(updated.metrics.status, RunStatus::Completed);

    // Secrets in evidence fields, quality_gate, and notes are redacted before hashing & FTS5 indexing
    let mut secret_ev = sample_evidence(
        "ev-secret-1",
        "vanilla_ddpm",
        "ada",
        "fp-secret-sk-ant-abcdefghijklmnopqrstuvwxyz1234",
        "amp_bf16",
    );
    secret_ev.quality_gate.insert(
        "api_key".to_string(),
        serde_json::json!("super_secret_key_value"),
    );
    secret_ev.quality_gate.insert(
        "note".to_string(),
        serde_json::json!("token ghp_0123456789abcdef0123456789abcdef0123"),
    );
    let stored_ev = store
        .record_evidence(
            &secret_ev,
            Some("Used hf_abcdefghijklmnopqrstuvwxyz0123456789 in run"),
        )
        .unwrap();
    assert!(!stored_ev.environment_fingerprint.contains("sk-ant-"));
    assert_eq!(
        stored_ev.quality_gate.get("api_key").unwrap(),
        &serde_json::json!("[REDACTED]")
    );
    let check = store.verify_integrity("ev-secret-1").unwrap();
    assert!(check.valid, "{}", check.message);
    // Secret must not be findable via FTS5
    let fts_leak = store
        .search_knowledge(
            Some("abcdefghijklmnopqrstuvwxyz0123456789"),
            None,
            None,
            None,
            10,
        )
        .unwrap();
    assert!(fts_leak.is_empty());

    // Shared canonical digest vector matching Python adapters/_bundle_common.py
    let mut shared_qg = BTreeMap::new();
    shared_qg.insert("g4_dsc_drop".to_string(), serde_json::json!(0.002));
    shared_qg.insert("overall_status".to_string(), serde_json::json!("accepted"));
    let shared_vec = EvidenceRecord {
        evidence_id: "ev-shared-vector-001".to_string(),
        workload: "monai_unet_3d".to_string(),
        gpu_architecture: "ada".to_string(),
        gpu_model: "NVIDIA L4".to_string(),
        precision: "bf16".to_string(),
        technique: "amp_bf16+channels_last".to_string(),
        status: EvidenceStatus::Validated,
        baseline_run_id: "run-base-001".to_string(),
        candidate_run_id: "run-cand-001".to_string(),
        source_commit: "0123456789abcdef".to_string(),
        environment_fingerprint: "a3b2c1d0e4f567890123456789abcdef0123456789abcdef0123456789abcdef"
            .to_string(),
        speedup: Some(1.42),
        quality_gate: shared_qg,
        content_sha256: String::new(),
        created_at: "2026-12-04T12:00:00Z".to_string(),
    };
    let digest = compute_evidence_sha256(&shared_vec).unwrap();
    assert_eq!(
        digest,
        "c4844f6790f2f2bb6c1cab960fcb59c8aa700636bdcc68682cb284082abe73be"
    );

    // Scientific-notation small floats (1e-06) must normalize identically across Python & Rust
    let mut sci_vec = shared_vec.clone();
    sci_vec
        .quality_gate
        .insert("g1_forward_rel_l2".to_string(), serde_json::json!(1e-06));
    let sci_digest = compute_evidence_sha256(&sci_vec).unwrap();
    assert_eq!(
        sci_digest,
        "e0ef79774ce0ae930b1c80beaf671d05f88665030b613d6e617ffd57cf4a0e77"
    );

    // Lossless 15-sig-digit scientific notation distinguishes tiny floats like 1e-10 vs 2e-10
    let mut tiny_a = shared_vec.clone();
    tiny_a.quality_gate = BTreeMap::from([
        ("g1_forward_rel_l2".to_string(), serde_json::json!(1e-10)),
        ("overall_status".to_string(), serde_json::json!("accepted")),
    ]);
    let mut tiny_b = shared_vec.clone();
    tiny_b.quality_gate = BTreeMap::from([
        ("g1_forward_rel_l2".to_string(), serde_json::json!(2e-10)),
        ("overall_status".to_string(), serde_json::json!("accepted")),
    ]);
    let dig_1e10 = compute_evidence_sha256(&tiny_a).unwrap();
    let dig_2e10 = compute_evidence_sha256(&tiny_b).unwrap();
    assert_eq!(
        dig_1e10,
        "ed2062b15a06037ce1a56ef9bccb54e9512d5c374fb60f5c0704bcee07a870c7"
    );
    assert_eq!(
        dig_2e10,
        "a5cf6ed94a7f3faa699fa69893c443ccd52d05b862af6ceddbaf0a094a78b6c5"
    );
    assert_ne!(dig_1e10, dig_2e10);
}
