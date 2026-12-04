# ComputePilot V2 — System Architecture

ComputePilot V2 is a hardware-aware, evidence-driven GPU optimization, benchmarking, and scientific validation platform for PyTorch and scientific ML workloads. Rather than forking an existing coding agent, it augments **existing coding agents** through progressive-disclosure **Skills**, a consolidated **9-tool MCP stdio server**, a full-parity **Rust CLI**, a deterministic **Rust core engine**, and an isolated **Python/PyTorch subprocess worker**.

---

## 1. Five-Layer Architecture

```text
+-----------------------------------------------------------------------------+
| Layer 1: Existing Agents & Operators                                        |
|   Codex CLI  |  Antigravity  |  OpenCode  |  Claude Code  |  Human CLI      |
+-----------------------------------------------------------------------------+
        |  Progressive-Disclosure Skills (skills/)      | CLI / Shell
        v                                               v
+-----------------------------------------------------------------------------+
| Layer 2: Agent & Operator Interface Surface                                 |
|   - 14 Agent Skills (skills/compute-pilot/ + 13 specialist skills)          |
|   - Consolidated 9-Tool MCP Stdio Server (crates/pilot-mcp via rmcp)        |
|   - Full-Parity CLI (crates/pilot-cli via clap)                             |
+-----------------------------------------------------------------------------+
        |  Typed Rust Crate APIs
        v
+-----------------------------------------------------------------------------+
| Layer 3: Rust Core Engine (crates/)                                         |
|   pilot-core       | Policy engine, schemas, budget/ROI, redaction, paths   |
|   pilot-hardware   | NVML + sysinfo probing, hardware/env profile matching  |
|   pilot-knowledge  | SQLite + FTS5 evidence & optimization knowledge base   |
|   pilot-runner     | Allowlisted subprocess runner, bundle export/import    |
|   pilot-benchmark  | 8-step protocol, A/A noise floor, thermal drift guard  |
|   pilot-validation | G0-G5 correctness & speedup gate evaluator             |
+-----------------------------------------------------------------------------+
        |  JSON / JSONL over stdio & temp artifacts (allowlisted modules)
        v
+-----------------------------------------------------------------------------+
| Layer 4: Python / PyTorch Subprocess Worker (python/computepilot_worker/)   |
|   ZeroTouchCommandHarness (Level 1) | WorkloadHarness ABC (Level 2)         |
|   PyTorch profiler | AMP / torch.compile / SDPA adapters | G0-G4 checks     |
+-----------------------------------------------------------------------------+
        |  Environment Profiles & Adapters (profiles/environments/, adapters/)
        v
+-----------------------------------------------------------------------------+
| Layer 5: Execution Targets                                                  |
|   Live Local/Lab: local, wsl (/dev/dxg)                                     |
|   Bundle Export/Import: colab, kaggle (zero embedded secrets)               |
|   Opt-In Remote Live: modal, lab remote (disabled by default; budget-capped)|
+-----------------------------------------------------------------------------+
```

---

## 2. Layer 2: Consolidated 9-Tool MCP Surface & Full CLI Parity

ComputePilot V2 intentionally consolidates its MCP tool surface to **9 tools** implemented in `crates/pilot-mcp` (`rmcp` stdio transport) to minimize agent tool-selection overhead and context bloat:

| # | MCP Tool | Responsibility | Primary Crates |
|---:|---|---|---|
| 1 | `detect_environment` | Probes GPU model, compute capability, VRAM, driver/CUDA/PyTorch versions, CPU/RAM, and execution environment (`local`, `wsl`, `colab`, `kaggle`, `modal`), matching `profiles/hardware/*.toml` and `profiles/environments/*.toml`. | `pilot-hardware`, `pilot-core` |
| 2 | `inspect_project` | Read-only static inspection of Python AST (`rustpython-parser`), training scripts, configs, precision/dataloader patterns, and protected paths (`eval/**`, `datasets/**`, `checkpoints/**`). | `pilot-core`, `pilot-runner` |
| 3 | `recommend_optimizations` | Ranks hardware-supported optimization techniques using detected SM capabilities, workload kind, and historical SQLite+FTS5 evidence. | `pilot-knowledge`, `pilot-hardware`, `pilot-core` |
| 4 | `plan_benchmark` | Creates a validated `plan.schema.json` execution plan with A/A repeat count, interleaved `A->B->A->B` schedule, thermal limits, ROI projection, and explicit `gpu_authorized` / budget checks. | `pilot-benchmark`, `pilot-core` |
| 5 | `run_benchmark` | Executes baseline, A/A repeats, or candidate runs via allowlisted `computepilot_worker.*` modules (or exports/imports Colab/Kaggle bundles), capturing NVML telemetry and profiler summaries. | `pilot-runner`, `pilot-benchmark`, `pilot-hardware` |
| 6 | `validate_candidate` | Evaluates gates **G0–G5** against `validation.schema.json`, outputting `accepted`, `provisional_candidate` (G0–G3 only), or `rejected`. | `pilot-validation`, `pilot-core` |
| 7 | `compare_and_report` | Compares baseline vs candidate runs, verifies speedup above A/A noise floor, separates `torch.compile` compile time, computes ROI, and seals an immutable `evidence.schema.json` receipt (`content_sha256`). | `pilot-benchmark`, `pilot-validation`, `pilot-knowledge` |
| 8 | `query_knowledge` | Full-text (FTS5) and structured query across stored empirical evidence receipts, hardware-specific optimization notes, and failure postmortems. | `pilot-knowledge` |
| 9 | `manage_run` | Lists active/past runs, inspects run status and redacted logs, cancels running jobs, imports bundle results, or triggers immediate fallback/revert on gate failure. | `pilot-runner`, `pilot-knowledge` |

### Full CLI Parity

Every MCP tool maps 1-to-1 to a `pilot-cli` subcommand (with `--json` machine-readable output and human-readable tables), ensuring identical policy enforcement, schema validation, and evidence generation in CI pipelines, shell scripts, and headless environments without an MCP host.

### Progressive-Disclosure Agent Skills (`skills/`)

Rather than loading large reference manuals into every prompt, agents first load `skills/compute-pilot/SKILL.md` (the master router enforcing the 8 Master Rules) and lazily load only the specialist skills relevant to the current task:
`hardware-detection`, `pytorch-performance`, `gpu-profiling`, `mixed-precision`, `memory-optimization`, `data-pipeline`, `compiler-optimization`, `diffusion-training`, `numerical-validation`, `medical-image-validation`, `cloud-cost-optimization`, `benchmark-evidence`, and `rust-migration`.

---

## 3. Layer 3: Rust Core Engine & SQLite+FTS5 Knowledge Engine

### Workspace Crates (`Cargo.toml`)

- **`pilot-core`**: Shared domain models, `schemas/*.schema.json` alignment, policy loader (`policies/default.toml`, `policies/research-strict.toml`, `policies/cpu-only.toml`), secret redaction regexes, protected-path glob guards, and ROI calculators.
- **`pilot-hardware`**: Native telemetry via `nvml-wrapper` and `sysinfo`; degrades cleanly to CPU fallback (`profiles/hardware/cpu.toml`) when NVML is absent.
- **`pilot-knowledge`**: Embedded SQLite (`rusqlite` with `bundled` SQLite) + **FTS5** virtual tables indexing:
  - Content-addressed immutable evidence records (`evidence.schema.json`, keyed by `evidence_id` and verified with `content_sha256`).
  - Hardware-architecture and precision compatibility overrides (`runtime_evidence_overrides = true` in `profiles/hardware/*.toml`).
  - Ranked optimization patterns and known pitfalls searchable via `query_knowledge`.
- **`pilot-runner`**: Strictly enforces `disallow_shell_injection = true`, executable allowlists (`allowed_python_executables`), module allowlists (`computepilot_worker.{cli,runner,profiler,validator}`), environment variable allowlists (`allowed_env_vars`), timeouts, and log/evidence redaction.
- **`pilot-benchmark`**: Implements the 8-step benchmark state machine (`docs/benchmark-protocol.md`).
- **`pilot-validation`**: Implements G0–G5 gate evaluation (`docs/numerical-safety.md`).

---

## 4. Layer 4: Python / PyTorch Subprocess Worker (JSON / JSONL)

Rust never links `libtorch` directly. Instead, `pilot-runner` spawns an allowlisted Python interpreter executing a `computepilot_worker.*` module (`python/computepilot_worker/`):

- **Control & Telemetry Channel:** Request payloads and structured result/event streams are exchanged as schema-validated **JSON / JSONL** records (conforming to `schemas/workload.schema.json`, `schemas/benchmark.schema.json`, and `schemas/validation.schema.json`).
- **Isolation & Safety:** Crashes, CUDA OOMs, or `torch.compile` faults inside PyTorch stay isolated to the worker process; `pilot-runner` captures exit codes, enforces wall-clock timeouts, and redacts any secrets before persisting logs.
- **Two Harness Levels:** Supports both Level 1 zero-touch CLI wrapping (`ZeroTouchCommandHarness`) and Level 2 deterministic PyTorch hooks (`WorkloadHarness` ABC). See `docs/workload-harness-contract.md`.

---

## 5. Layer 5: Execution Environments (Export-Import Bundle vs Live Runners)

ComputePilot V2 supports five environment profiles under `profiles/environments/`:

| Environment | `execution_mode` | Billing Model | Default GPU Auth | Mechanism |
|---|---|---|---|---|
| `local` | `live_local` | `free_local` | `false` (opt-in) | Direct local subprocess execution + live NVML telemetry. |
| `wsl` | `live_local` | `free_local` | `false` (opt-in) | Direct execution over `/dev/dxg` WDDM GPU passthrough; flags `/mnt/*` I/O bottlenecks and pinned-memory caveats. |
| `colab` | `export_import_bundle` | `free_quota` | `false` | Exports a self-contained bundle for manual/notebook execution in Google Colab; imports signed/hashed result artifacts back into `pilot-knowledge`. |
| `kaggle` | `export_import_bundle` | `free_quota` | `false` | Exports a self-contained bundle for Kaggle GPU quotas; imports result JSONs back locally without embedding Kaggle API credentials. |
| `modal` | `opt_in_remote` | `per_second_paid` | `false` | Paid serverless GPU runner (and remote lab targets). Disabled by default (`allow_remote_execution = false`); requires explicit remote opt-in, GPU auth, and a strict `max_cost_usd` cap. |

### Why Export-Import Bundles (`colab` / `kaggle`) Differ from Live Runners (`modal` / `local` / `wsl` / Lab)

1. **No Remote Credential Leakage:** `colab` and `kaggle` profiles set `disallow_secret_embedding_in_bundle = true` and `allow_remote_execution = false`. Exported bundles contain only the frozen workload contract, benchmark plan, and deterministic runner script—never API keys or user tokens.
2. **Quota & Browser-Session Compatibility:** Free notebook environments often lack persistent SSH/API daemons. Export-import lets the operator run the exact interleaved `A->B->A->B` protocol inside the notebook session and bring back a verifiable result artifact (`content_sha256` + `environment_fingerprint`) for local `validate_candidate` and `compare_and_report`.
3. **Live Runners (`local`, `wsl`, Lab, `modal`):** Provide automated end-to-end orchestration, real-time cancellation via `manage_run`, and continuous NVML/thermal monitoring; paid `modal` runs additionally require explicit budget and remote authorization gates before dispatch.
