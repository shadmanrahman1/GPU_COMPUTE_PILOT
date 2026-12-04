//! ComputePilot V2 hardware detection and architecture profile resolution.

pub mod detect;
pub mod profile;

pub use detect::{compute_environment_fingerprint, detect_environment, parse_nvidia_smi_csv};
pub use profile::{infer_architecture, resolve_hardware_profile};
