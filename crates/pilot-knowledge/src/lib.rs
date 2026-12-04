//! ComputePilot V2 SQLite + FTS5 empirical knowledge and evidence store.

pub mod store;

pub use store::{
    IntegrityVerification, KnowledgeError, KnowledgeStore, StoredRun, StoredValidation,
    canonical_json_string, compute_evidence_sha256,
};
