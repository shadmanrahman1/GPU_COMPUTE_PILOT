//! ComputePilot V2 core domain types, configuration, static Python AST inspection,
//! policy enforcement, and hardware-aware recommendation engine.

pub mod config;
pub mod inspector;
pub mod policy;
pub mod recommender;
pub mod types;

pub use config::{
    ConfigError, PolicyConfig, default_environment_profiles, default_hardware_profiles,
    derive_capabilities, load_environment_profiles, load_hardware_profiles, load_plan, load_policy,
    load_workload, save_plan, save_plan_with_policy,
};
pub use inspector::{inspect_project, inspect_python_source};
pub use policy::{PolicyDecision, PolicyEngine};
pub use recommender::recommend_optimizations;
pub use types::*;
