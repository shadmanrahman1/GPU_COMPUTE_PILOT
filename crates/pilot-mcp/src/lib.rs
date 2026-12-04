//! ComputePilot V2 RMCP stdio MCP server exposing 9 consolidated tools.

pub mod server;
pub mod tools;

pub use server::{ComputePilotMcpServer, serve_stdio};
pub use tools::{
    AaNoiseOutput, ActiveRunView, CompareAndReportInput, CompareAndReportOutput,
    DetectEnvironmentInput, DetectEnvironmentOutput, InspectProjectInput, InspectProjectOutput,
    ManageRunInput, ManageRunOutput, McpServerState, PlanBenchmarkInput, PlanBenchmarkOutput,
    QueryKnowledgeInput, QueryKnowledgeOutput, RecommendOptimizationsInput,
    RecommendOptimizationsOutput, RunBenchmarkInput, RunBenchmarkOutput, StoredRunView,
    ValidateCandidateInput, ValidateCandidateOutput,
};
