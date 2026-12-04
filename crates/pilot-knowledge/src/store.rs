//! SQLite + FTS5 empirical knowledge and evidence store.
//!
//! Stores benchmark runs, G0..G5 validation reports, and content-addressed immutable
//! empirical evidence records with full-text search (`evidence_fts`), WAL concurrency,
//! fingerprint-based staleness invalidation, and SHA-256 tamper verification.

use chrono::Utc;
use pilot_core::{
    BenchmarkMetrics, EvidenceRecord, EvidenceStatus, PolicyConfig, PolicyEngine, RunStatus,
    ValidationReport, ValidationVerdict,
};
use rusqlite::{Connection, OptionalExtension, params, types::Value};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use thiserror::Error;
use tracing::debug;

const CURRENT_SCHEMA_VERSION: i64 = 1;

/// Errors returned by [`KnowledgeStore`].
#[derive(Debug, Error)]
pub enum KnowledgeError {
    #[error("I/O error preparing store path {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("evidence record '{0}' is immutable and already exists")]
    ImmutableEvidence(String),
    #[error("run record '{0}' is immutable and already exists")]
    ImmutableRun(String),
    #[error("write blocked by policy: {0}")]
    PolicyDenied(String),
    #[error("evidence record '{0}' not found")]
    NotFound(String),
    #[error("invalid data in store: {0}")]
    CorruptData(String),
}

/// Persisted benchmark run record along with execution provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredRun {
    pub metrics: BenchmarkMetrics,
    pub environment_fingerprint: String,
    pub source_commit: String,
    pub created_at: String,
}

/// Persisted validation report along with persistence timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredValidation {
    pub report: ValidationReport,
    pub created_at: String,
}

/// Result of verifying SHA-256 content addressing and column consistency for an evidence record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrityVerification {
    pub evidence_id: String,
    pub valid: bool,
    pub status: EvidenceStatus,
    pub expected_sha256: String,
    pub actual_sha256: String,
    pub message: String,
}

/// Canonical immutable evidence payload used to compute `content_sha256`.
///
/// Fields are declared in strict alphabetical key order to produce byte-for-byte
/// identical compact JSON as Python's `json.dumps(..., sort_keys=True, separators=(",", ":"))`.
/// Lifecycle `status` and `created_at` are excluded from the canonical receipt hash.
#[derive(Serialize)]
struct CanonicalEvidencePayload<'a> {
    baseline_run_id: &'a str,
    candidate_run_id: &'a str,
    environment_fingerprint: &'a str,
    evidence_id: &'a str,
    gpu_architecture: &'a str,
    gpu_model: &'a str,
    precision: &'a str,
    quality_gate: &'a BTreeMap<String, serde_json::Value>,
    source_commit: &'a str,
    speedup: Option<f64>,
    technique: &'a str,
    workload: &'a str,
}

/// SQLite-backed empirical knowledge store with WAL mode and FTS5 indexing.
pub struct KnowledgeStore {
    conn: Connection,
}

impl KnowledgeStore {
    /// Opens (or creates) a persistent SQLite knowledge store at `path` in WAL mode
    /// after verifying [`PolicyEngine::check_path_writable`] against [`PolicyConfig::default`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, KnowledgeError> {
        Self::open_with_policy(path, &PolicyConfig::default())
    }

    /// Opens (or creates) a persistent SQLite knowledge store at `path` after verifying `policy`.
    pub fn open_with_policy(
        path: impl AsRef<Path>,
        policy: &PolicyConfig,
    ) -> Result<Self, KnowledgeError> {
        let path = path.as_ref();
        let decision = PolicyEngine::check_path_writable(path, policy);
        if !decision.is_allowed() {
            return Err(KnowledgeError::PolicyDenied(decision.reasons.join("; ")));
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| KnowledgeError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Opens an ephemeral in-memory SQLite knowledge store (ideal for unit tests).
    pub fn open_in_memory() -> Result<Self, KnowledgeError> {
        let conn = Connection::open_in_memory()?;
        let store = Self { conn };
        store.migrate()?;
        Ok(store)
    }

    /// Runs idempotent schema migrations.
    fn migrate(&self) -> Result<(), KnowledgeError> {
        self.conn.pragma_update(None, "foreign_keys", "ON")?;

        let version: i64 = self
            .conn
            .query_row("PRAGMA user_version;", [], |row| row.get(0))?;

        if version < 1 {
            self.conn.execute_batch(
                r#"
                BEGIN;

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    technique TEXT NOT NULL,
                    status TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    environment_fingerprint TEXT NOT NULL,
                    source_commit TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_runs_plan_id ON runs(plan_id);
                CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);

                CREATE TABLE IF NOT EXISTS validations (
                    run_id TEXT PRIMARY KEY,
                    baseline_run_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_validations_baseline ON validations(baseline_run_id);

                CREATE TABLE IF NOT EXISTS evidence (
                    evidence_id TEXT PRIMARY KEY,
                    workload TEXT NOT NULL,
                    gpu_architecture TEXT NOT NULL,
                    gpu_model TEXT NOT NULL,
                    precision TEXT NOT NULL,
                    technique TEXT NOT NULL,
                    status TEXT NOT NULL,
                    baseline_run_id TEXT NOT NULL,
                    candidate_run_id TEXT NOT NULL,
                    source_commit TEXT NOT NULL,
                    environment_fingerprint TEXT NOT NULL,
                    speedup REAL,
                    quality_gate TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_evidence_lookup
                    ON evidence(workload, gpu_architecture, status);
                CREATE INDEX IF NOT EXISTS idx_evidence_fingerprint
                    ON evidence(environment_fingerprint);

                CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts USING fts5(
                    evidence_id,
                    workload,
                    gpu_architecture,
                    gpu_model,
                    technique,
                    status,
                    notes,
                    content='evidence',
                    content_rowid='rowid'
                );

                CREATE TRIGGER IF NOT EXISTS evidence_ai AFTER INSERT ON evidence BEGIN
                    INSERT INTO evidence_fts(
                        rowid, evidence_id, workload, gpu_architecture, gpu_model, technique, status, notes
                    ) VALUES (
                        new.rowid, new.evidence_id, new.workload, new.gpu_architecture, new.gpu_model, new.technique, new.status, new.notes
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS evidence_ad AFTER DELETE ON evidence BEGIN
                    INSERT INTO evidence_fts(
                        evidence_fts, rowid, evidence_id, workload, gpu_architecture, gpu_model, technique, status, notes
                    ) VALUES (
                        'delete', old.rowid, old.evidence_id, old.workload, old.gpu_architecture, old.gpu_model, old.technique, old.status, old.notes
                    );
                END;

                CREATE TRIGGER IF NOT EXISTS evidence_au AFTER UPDATE ON evidence BEGIN
                    INSERT INTO evidence_fts(
                        evidence_fts, rowid, evidence_id, workload, gpu_architecture, gpu_model, technique, status, notes
                    ) VALUES (
                        'delete', old.rowid, old.evidence_id, old.workload, old.gpu_architecture, old.gpu_model, old.technique, old.status, old.notes
                    );
                    INSERT INTO evidence_fts(
                        rowid, evidence_id, workload, gpu_architecture, gpu_model, technique, status, notes
                    ) VALUES (
                        new.rowid, new.evidence_id, new.workload, new.gpu_architecture, new.gpu_model, new.technique, new.status, new.notes
                    );
                END;

                PRAGMA user_version = 1;
                COMMIT;
                "#,
            )?;
            debug!("Migrated KnowledgeStore schema to version {CURRENT_SCHEMA_VERSION}");
        }

        Ok(())
    }

    /// Saves an immutable benchmark run record after secret redaction.
    ///
    /// Returns [`KnowledgeError::ImmutableRun`] if `metrics.run_id` already exists.
    pub fn save_run(
        &self,
        metrics: &BenchmarkMetrics,
        environment_fingerprint: &str,
        source_commit: &str,
    ) -> Result<(), KnowledgeError> {
        let mut clean_metrics = metrics.clone();
        clean_metrics.run_id = PolicyEngine::redact_secrets(&clean_metrics.run_id);
        clean_metrics.plan_id = PolicyEngine::redact_secrets(&clean_metrics.plan_id);
        clean_metrics.technique = PolicyEngine::redact_secrets(&clean_metrics.technique);
        if let Some(ref mut ps) = clean_metrics.profiler_summary {
            ps.top_ops = ps
                .top_ops
                .iter()
                .map(|op| PolicyEngine::redact_secrets(op))
                .collect();
            for v in ps.extra.values_mut() {
                *v = redact_json_value(v);
            }
        }

        let exists: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM runs WHERE run_id = ?1)",
            params![clean_metrics.run_id],
            |row| row.get(0),
        )?;
        if exists {
            return Err(KnowledgeError::ImmutableRun(clean_metrics.run_id));
        }

        let role = enum_to_snake_str(&clean_metrics.role)?;
        let status = enum_to_snake_str(&clean_metrics.status)?;
        let metrics_json = PolicyEngine::redact_secrets(&serde_json::to_string(&clean_metrics)?);
        let clean_fp = PolicyEngine::redact_secrets(environment_fingerprint);
        let clean_commit = PolicyEngine::redact_secrets(source_commit);
        let created_at = Utc::now().to_rfc3339();

        self.conn.execute(
            r#"
            INSERT INTO runs (
                run_id, plan_id, role, technique, status, metrics_json,
                environment_fingerprint, source_commit, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            "#,
            params![
                clean_metrics.run_id,
                clean_metrics.plan_id,
                role,
                clean_metrics.technique,
                status,
                metrics_json,
                clean_fp,
                clean_commit,
                created_at
            ],
        )?;
        Ok(())
    }

    /// Updates only the execution status of an existing run (e.g. `running -> completed`).
    pub fn update_run_status(&self, run_id: &str, status: RunStatus) -> Result<(), KnowledgeError> {
        let existing = self.get_run(run_id)?;
        let Some(mut stored) = existing else {
            return Err(KnowledgeError::NotFound(run_id.to_string()));
        };
        stored.metrics.status = status;
        let status_str = enum_to_snake_str(&status)?;
        let metrics_json = PolicyEngine::redact_secrets(&serde_json::to_string(&stored.metrics)?);
        self.conn.execute(
            "UPDATE runs SET status = ?1, metrics_json = ?2 WHERE run_id = ?3",
            params![status_str, metrics_json, run_id],
        )?;
        Ok(())
    }

    /// Retrieves a persisted benchmark run by `run_id`.
    pub fn get_run(&self, run_id: &str) -> Result<Option<StoredRun>, KnowledgeError> {
        let row = self
            .conn
            .query_row(
                r#"
                SELECT metrics_json, environment_fingerprint, source_commit, created_at
                FROM runs
                WHERE run_id = ?1
                "#,
                params![run_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()?;

        match row {
            Some((metrics_json, environment_fingerprint, source_commit, created_at)) => {
                let metrics: BenchmarkMetrics = serde_json::from_str(&metrics_json)?;
                Ok(Some(StoredRun {
                    metrics,
                    environment_fingerprint,
                    source_commit,
                    created_at,
                }))
            }
            None => Ok(None),
        }
    }

    /// Lists benchmark runs, optionally filtered by `plan_id`, newest first.
    pub fn list_runs(
        &self,
        plan_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<StoredRun>, KnowledgeError> {
        let limit_i64 = i64::try_from(limit.max(1)).unwrap_or(i64::MAX);
        let mut results = Vec::new();

        if let Some(pid) = plan_id {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT metrics_json, environment_fingerprint, source_commit, created_at
                FROM runs
                WHERE plan_id = ?1
                ORDER BY rowid DESC
                LIMIT ?2
                "#,
            )?;
            let rows = stmt.query_map(params![pid, limit_i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?;
            for r in rows {
                let (metrics_json, environment_fingerprint, source_commit, created_at) = r?;
                results.push(StoredRun {
                    metrics: serde_json::from_str(&metrics_json)?,
                    environment_fingerprint,
                    source_commit,
                    created_at,
                });
            }
        } else {
            let mut stmt = self.conn.prepare(
                r#"
                SELECT metrics_json, environment_fingerprint, source_commit, created_at
                FROM runs
                ORDER BY rowid DESC
                LIMIT ?1
                "#,
            )?;
            let rows = stmt.query_map(params![limit_i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?;
            for r in rows {
                let (metrics_json, environment_fingerprint, source_commit, created_at) = r?;
                results.push(StoredRun {
                    metrics: serde_json::from_str(&metrics_json)?,
                    environment_fingerprint,
                    source_commit,
                    created_at,
                });
            }
        }

        Ok(results)
    }

    /// Saves a G0..G5 [`ValidationReport`] keyed by `report.run_id` after secret redaction.
    pub fn save_validation(&self, report: &ValidationReport) -> Result<(), KnowledgeError> {
        let mut clean_report = report.clone();
        clean_report.run_id = PolicyEngine::redact_secrets(&clean_report.run_id);
        clean_report.baseline_run_id = PolicyEngine::redact_secrets(&clean_report.baseline_run_id);
        for gate in &mut clean_report.gates {
            gate.message = PolicyEngine::redact_secrets(&gate.message);
            gate.metrics = redact_json_map(&gate.metrics);
        }

        let verdict = verdict_to_str(clean_report.overall_status);
        let report_json = PolicyEngine::redact_secrets(&serde_json::to_string(&clean_report)?);
        let created_at = Utc::now().to_rfc3339();

        self.conn.execute(
            r#"
            INSERT INTO validations (run_id, baseline_run_id, verdict, report_json, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ON CONFLICT(run_id) DO UPDATE SET
                baseline_run_id = excluded.baseline_run_id,
                verdict = excluded.verdict,
                report_json = excluded.report_json
            "#,
            params![
                clean_report.run_id,
                clean_report.baseline_run_id,
                verdict,
                report_json,
                created_at
            ],
        )?;
        Ok(())
    }

    /// Retrieves a persisted validation report by candidate `run_id`.
    pub fn get_validation(&self, run_id: &str) -> Result<Option<StoredValidation>, KnowledgeError> {
        let row = self
            .conn
            .query_row(
                "SELECT report_json, created_at FROM validations WHERE run_id = ?1",
                params![run_id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?;

        match row {
            Some((report_json, created_at)) => {
                let report: ValidationReport = serde_json::from_str(&report_json)?;
                Ok(Some(StoredValidation { report, created_at }))
            }
            None => Ok(None),
        }
    }

    /// Records a new content-addressed [`EvidenceRecord`] with optional searchable notes.
    ///
    /// Computes the deterministic SHA-256 `content_sha256` over the immutable measurement
    /// payload and enforces immutability: attempting to record an existing `evidence_id`
    /// returns [`KnowledgeError::ImmutableEvidence`].
    pub fn record_evidence(
        &self,
        record: &EvidenceRecord,
        notes: Option<&str>,
    ) -> Result<EvidenceRecord, KnowledgeError> {
        let mut stored = redact_evidence_record(record);
        if stored.created_at.trim().is_empty() {
            stored.created_at = Utc::now().to_rfc3339();
        }

        let exists: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM evidence WHERE evidence_id = ?1)",
            params![stored.evidence_id],
            |row| row.get(0),
        )?;
        if exists {
            return Err(KnowledgeError::ImmutableEvidence(
                stored.evidence_id.clone(),
            ));
        }

        stored.content_sha256 = compute_evidence_sha256(&stored)?;

        let quality_gate_json =
            PolicyEngine::redact_secrets(&serde_json::to_string(&stored.quality_gate)?);
        let payload_json = PolicyEngine::redact_secrets(&serde_json::to_string(&stored)?);
        let status_str = stored.status.to_string();
        let notes_str = PolicyEngine::redact_secrets(notes.unwrap_or(""));

        self.conn.execute(
            r#"
            INSERT INTO evidence (
                evidence_id, workload, gpu_architecture, gpu_model, precision, technique,
                status, baseline_run_id, candidate_run_id, source_commit, environment_fingerprint,
                speedup, quality_gate, content_sha256, payload_json, notes, created_at
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6,
                ?7, ?8, ?9, ?10, ?11,
                ?12, ?13, ?14, ?15, ?16, ?17
            )
            "#,
            params![
                stored.evidence_id,
                stored.workload,
                stored.gpu_architecture,
                stored.gpu_model,
                stored.precision,
                stored.technique,
                status_str,
                stored.baseline_run_id,
                stored.candidate_run_id,
                stored.source_commit,
                stored.environment_fingerprint,
                stored.speedup,
                quality_gate_json,
                stored.content_sha256,
                payload_json,
                notes_str,
                stored.created_at
            ],
        )?;

        Ok(stored)
    }

    /// Searches empirical evidence using FTS5 full-text matching and structured filters.
    pub fn search_knowledge(
        &self,
        query: Option<&str>,
        gpu_arch: Option<&str>,
        workload: Option<&str>,
        status: Option<EvidenceStatus>,
        limit: usize,
    ) -> Result<Vec<EvidenceRecord>, KnowledgeError> {
        let mut sql = String::from(
            r#"
            SELECT e.evidence_id, e.workload, e.gpu_architecture, e.gpu_model, e.precision,
                   e.technique, e.status, e.baseline_run_id, e.candidate_run_id,
                   e.source_commit, e.environment_fingerprint, e.speedup,
                   e.quality_gate, e.content_sha256, e.created_at
            FROM evidence e
            "#,
        );

        let fts_query = query.and_then(sanitize_fts_query);
        let mut conditions: Vec<String> = Vec::new();
        let mut bind_values: Vec<Value> = Vec::new();

        if let Some(ref fts) = fts_query {
            sql.push_str("JOIN evidence_fts f ON f.rowid = e.rowid ");
            conditions.push("evidence_fts MATCH ?".to_string());
            bind_values.push(Value::Text(fts.clone()));
        }

        if let Some(arch) = gpu_arch.map(str::trim).filter(|s| !s.is_empty()) {
            conditions.push("LOWER(e.gpu_architecture) = LOWER(?)".to_string());
            bind_values.push(Value::Text(arch.to_string()));
        }

        if let Some(wl) = workload.map(str::trim).filter(|s| !s.is_empty()) {
            conditions.push("LOWER(e.workload) = LOWER(?)".to_string());
            bind_values.push(Value::Text(wl.to_string()));
        }

        if let Some(st) = status {
            conditions.push("e.status = ?".to_string());
            bind_values.push(Value::Text(st.to_string()));
        }

        if !conditions.is_empty() {
            sql.push_str("WHERE ");
            sql.push_str(&conditions.join(" AND "));
            sql.push(' ');
        }

        if fts_query.is_some() {
            sql.push_str("ORDER BY bm25(evidence_fts), e.rowid DESC ");
        } else {
            sql.push_str("ORDER BY e.rowid DESC ");
        }

        sql.push_str("LIMIT ?");
        let limit_i64 = i64::try_from(limit.max(1)).unwrap_or(i64::MAX);
        bind_values.push(Value::Integer(limit_i64));

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(bind_values.iter()), |row| {
            let status_raw: String = row.get(6)?;
            let qg_raw: String = row.get(12)?;
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                status_raw,
                row.get::<_, String>(7)?,
                row.get::<_, String>(8)?,
                row.get::<_, String>(9)?,
                row.get::<_, String>(10)?,
                row.get::<_, Option<f64>>(11)?,
                qg_raw,
                row.get::<_, String>(13)?,
                row.get::<_, String>(14)?,
            ))
        })?;

        let mut records = Vec::new();
        for row in rows {
            let (
                evidence_id,
                workload,
                gpu_architecture,
                gpu_model,
                precision,
                technique,
                status_raw,
                baseline_run_id,
                candidate_run_id,
                source_commit,
                environment_fingerprint,
                speedup,
                qg_raw,
                content_sha256,
                created_at,
            ) = row?;

            let status_parsed: EvidenceStatus =
                status_raw.parse().map_err(KnowledgeError::CorruptData)?;
            let quality_gate: BTreeMap<String, serde_json::Value> = serde_json::from_str(&qg_raw)?;

            records.push(EvidenceRecord {
                evidence_id,
                workload,
                gpu_architecture,
                gpu_model,
                precision,
                technique,
                status: status_parsed,
                baseline_run_id,
                candidate_run_id,
                source_commit,
                environment_fingerprint,
                speedup,
                quality_gate,
                content_sha256,
                created_at,
            });
        }

        Ok(records)
    }

    /// Marks evidence records whose `environment_fingerprint` does not match `current_fingerprint`
    /// as [`EvidenceStatus::Invalidated`], returning the number of invalidated records.
    pub fn invalidate_stale(&self, current_fingerprint: &str) -> Result<usize, KnowledgeError> {
        let updated = self.conn.execute(
            r#"
            UPDATE evidence
            SET status = 'invalidated'
            WHERE environment_fingerprint != ?1
              AND status != 'invalidated'
            "#,
            params![current_fingerprint],
        )?;
        Ok(updated)
    }

    /// Marks evidence records for a specific `workload` with mismatched fingerprint as `Invalidated`.
    pub fn invalidate_stale_for_workload(
        &self,
        workload: &str,
        current_fingerprint: &str,
    ) -> Result<usize, KnowledgeError> {
        let updated = self.conn.execute(
            r#"
            UPDATE evidence
            SET status = 'invalidated'
            WHERE LOWER(workload) = LOWER(?1)
              AND environment_fingerprint != ?2
              AND status != 'invalidated'
            "#,
            params![workload, current_fingerprint],
        )?;
        Ok(updated)
    }

    /// Verifies the cryptographic SHA-256 digest and stored column integrity of `evidence_id`.
    pub fn verify_integrity(
        &self,
        evidence_id: &str,
    ) -> Result<IntegrityVerification, KnowledgeError> {
        let row = self
            .conn
            .query_row(
                r#"
                SELECT workload, gpu_architecture, gpu_model, precision, technique,
                       status, baseline_run_id, candidate_run_id, source_commit,
                       environment_fingerprint, speedup, quality_gate,
                       content_sha256, payload_json, created_at
                FROM evidence
                WHERE evidence_id = ?1
                "#,
                params![evidence_id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, String>(5)?,
                        row.get::<_, String>(6)?,
                        row.get::<_, String>(7)?,
                        row.get::<_, String>(8)?,
                        row.get::<_, String>(9)?,
                        row.get::<_, Option<f64>>(10)?,
                        row.get::<_, String>(11)?,
                        row.get::<_, String>(12)?,
                        row.get::<_, String>(13)?,
                        row.get::<_, String>(14)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            workload,
            gpu_architecture,
            gpu_model,
            precision,
            technique,
            status_raw,
            baseline_run_id,
            candidate_run_id,
            source_commit,
            environment_fingerprint,
            speedup,
            qg_raw,
            stored_sha256,
            payload_json,
            created_at,
        )) = row
        else {
            return Err(KnowledgeError::NotFound(evidence_id.to_string()));
        };

        let status: EvidenceStatus = status_raw.parse().map_err(KnowledgeError::CorruptData)?;
        let quality_gate: BTreeMap<String, serde_json::Value> = serde_json::from_str(&qg_raw)?;

        let reconstructed = EvidenceRecord {
            evidence_id: evidence_id.to_string(),
            workload,
            gpu_architecture,
            gpu_model,
            precision,
            technique,
            status,
            baseline_run_id,
            candidate_run_id,
            source_commit,
            environment_fingerprint,
            speedup,
            quality_gate,
            content_sha256: stored_sha256.clone(),
            created_at,
        };

        let actual_sha256 = compute_evidence_sha256(&reconstructed)?;
        let payload_record: EvidenceRecord = serde_json::from_str(&payload_json)?;
        let payload_sha256 = compute_evidence_sha256(&payload_record)?;

        let columns_match_payload = payload_record.evidence_id == reconstructed.evidence_id
            && payload_record.workload == reconstructed.workload
            && payload_record.gpu_architecture == reconstructed.gpu_architecture
            && payload_record.gpu_model == reconstructed.gpu_model
            && payload_record.precision == reconstructed.precision
            && payload_record.technique == reconstructed.technique
            && payload_record.baseline_run_id == reconstructed.baseline_run_id
            && payload_record.candidate_run_id == reconstructed.candidate_run_id
            && payload_record.source_commit == reconstructed.source_commit
            && payload_record.environment_fingerprint == reconstructed.environment_fingerprint
            && payload_record.speedup == reconstructed.speedup
            && payload_record.quality_gate == reconstructed.quality_gate
            && payload_record.created_at == reconstructed.created_at;

        let valid = stored_sha256 == actual_sha256
            && stored_sha256 == payload_sha256
            && columns_match_payload;

        let message = if valid {
            format!("SHA-256 content hash verified ({actual_sha256}); current status: {status}")
        } else {
            format!(
                "Integrity mismatch for '{evidence_id}': expected {stored_sha256}, computed {actual_sha256}"
            )
        };

        Ok(IntegrityVerification {
            evidence_id: evidence_id.to_string(),
            valid,
            status,
            expected_sha256: stored_sha256,
            actual_sha256,
            message,
        })
    }
}

fn format_canonical_f64(val: f64) -> Result<String, KnowledgeError> {
    if !val.is_finite() {
        return Err(KnowledgeError::CorruptData(
            "non-finite float in canonical JSON payload".to_string(),
        ));
    }
    if val == 0.0 {
        return Ok("0".to_string());
    }
    let raw = format!("{val:.15e}");
    let (mantissa_raw, exp_raw) = raw.split_once('e').ok_or_else(|| {
        KnowledgeError::CorruptData("unexpected scientific notation output".to_string())
    })?;
    let mut mantissa = mantissa_raw.to_string();
    if mantissa.contains('.') {
        while mantissa.ends_with('0') {
            mantissa.pop();
        }
        if mantissa.ends_with('.') {
            mantissa.pop();
        }
    }
    let exp: i32 = exp_raw.parse().map_err(|_| {
        KnowledgeError::CorruptData("invalid exponent in scientific notation".to_string())
    })?;
    Ok(format!("{mantissa}e{exp}"))
}

fn write_canonical_json(value: &serde_json::Value, out: &mut String) -> Result<(), KnowledgeError> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                let _ = write!(out, "{i}");
            } else if let Some(u) = n.as_u64() {
                let _ = write!(out, "{u}");
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_canonical_f64(f)?);
            } else {
                return Err(KnowledgeError::CorruptData(
                    "unsupported JSON number in canonical payload".to_string(),
                ));
            }
        }
        serde_json::Value::String(s) => {
            out.push_str(&serde_json::to_string(s)?);
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k)?);
                out.push(':');
                write_canonical_json(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serializes any JSON value with sorted keys and fixed-decimal float normalization
/// matching Python `adapters._bundle_common.canonical_json_bytes`.
pub fn canonical_json_string(value: &serde_json::Value) -> Result<String, KnowledgeError> {
    let mut out = String::new();
    write_canonical_json(value, &mut out)?;
    Ok(out)
}

/// Computes the deterministic SHA-256 hex digest over an evidence record's immutable payload.
pub fn compute_evidence_sha256(record: &EvidenceRecord) -> Result<String, KnowledgeError> {
    let payload = CanonicalEvidencePayload {
        baseline_run_id: &record.baseline_run_id,
        candidate_run_id: &record.candidate_run_id,
        environment_fingerprint: &record.environment_fingerprint,
        evidence_id: &record.evidence_id,
        gpu_architecture: &record.gpu_architecture,
        gpu_model: &record.gpu_model,
        precision: &record.precision,
        quality_gate: &record.quality_gate,
        source_commit: &record.source_commit,
        speedup: record.speedup,
        technique: &record.technique,
        workload: &record.workload,
    };
    let payload_val = serde_json::to_value(&payload)?;
    let canonical_json = canonical_json_string(&payload_val)?;
    let digest = Sha256::digest(canonical_json.as_bytes());
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Ok(hex)
}

fn is_sensitive_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    [
        "api_key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "auth_token",
        "access_token",
        "modal_token",
        "credential",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn redact_json_map(
    map: &BTreeMap<String, serde_json::Value>,
) -> BTreeMap<String, serde_json::Value> {
    let mut out = BTreeMap::new();
    for (k, v) in map {
        let clean_k = PolicyEngine::redact_secrets(k);
        let clean_v = if is_sensitive_key(&clean_k)
            && matches!(v, serde_json::Value::String(s) if !s.is_empty())
        {
            serde_json::Value::String("[REDACTED]".to_string())
        } else {
            redact_json_value(v)
        };
        out.insert(clean_k, clean_v);
    }
    out
}

fn redact_json_value(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::String(s) => serde_json::Value::String(PolicyEngine::redact_secrets(s)),
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(redact_json_value).collect())
        }
        serde_json::Value::Object(obj) => {
            let mut next = serde_json::Map::new();
            for (k, v) in obj {
                let clean_k = PolicyEngine::redact_secrets(k);
                let clean_v = if is_sensitive_key(&clean_k)
                    && matches!(v, serde_json::Value::String(s) if !s.is_empty())
                {
                    serde_json::Value::String("[REDACTED]".to_string())
                } else {
                    redact_json_value(v)
                };
                next.insert(clean_k, clean_v);
            }
            serde_json::Value::Object(next)
        }
        other => other.clone(),
    }
}

fn redact_evidence_record(record: &EvidenceRecord) -> EvidenceRecord {
    EvidenceRecord {
        evidence_id: PolicyEngine::redact_secrets(&record.evidence_id),
        workload: PolicyEngine::redact_secrets(&record.workload),
        gpu_architecture: PolicyEngine::redact_secrets(&record.gpu_architecture),
        gpu_model: PolicyEngine::redact_secrets(&record.gpu_model),
        precision: PolicyEngine::redact_secrets(&record.precision),
        technique: PolicyEngine::redact_secrets(&record.technique),
        status: record.status,
        baseline_run_id: PolicyEngine::redact_secrets(&record.baseline_run_id),
        candidate_run_id: PolicyEngine::redact_secrets(&record.candidate_run_id),
        source_commit: PolicyEngine::redact_secrets(&record.source_commit),
        environment_fingerprint: PolicyEngine::redact_secrets(&record.environment_fingerprint),
        speedup: record.speedup,
        quality_gate: redact_json_map(&record.quality_gate),
        content_sha256: record.content_sha256.clone(),
        created_at: PolicyEngine::redact_secrets(&record.created_at),
    }
}

fn sanitize_fts_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split_whitespace()
        .map(|tok| {
            tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '.' && c != '-')
        })
        .filter(|tok| !tok.is_empty())
        .map(|tok| format!("\"{}\"*", tok.replace('"', "")))
        .collect();

    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" "))
    }
}

fn enum_to_snake_str<T: Serialize>(value: &T) -> Result<String, KnowledgeError> {
    let v = serde_json::to_value(value)?;
    Ok(v.as_str().unwrap_or_default().to_string())
}

fn verdict_to_str(verdict: ValidationVerdict) -> &'static str {
    match verdict {
        ValidationVerdict::Accepted => "accepted",
        ValidationVerdict::ProvisionalCandidate => "provisional_candidate",
        ValidationVerdict::Rejected => "rejected",
    }
}
