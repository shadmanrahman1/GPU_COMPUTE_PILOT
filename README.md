<h1 align="center">ComputePilot V2</h1>

<p align="center"><strong>Benchmark PyTorch optimizations against both runtime noise and model quality.</strong></p>

<p align="center">
  <a href="https://github.com/shadmanrahman1/GPU_COMPUTE_PILOT/actions/workflows/ci.yml"><img src="https://github.com/shadmanrahman1/GPU_COMPUTE_PILOT/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="Apache 2.0 license"></a>
  <a href="docs/agent-integration.md"><img src="https://img.shields.io/badge/MCP-9%20tools-6f42c1.svg" alt="Nine MCP tools"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#connect-an-agent">Agent setup</a> ·
  <a href="#how-it-works">Architecture</a> ·
  <a href="#documentation">Docs</a>
</p>

ComputePilot is a toolkit for ML engineers and researchers testing changes such as mixed precision, compiler settings, memory layout, and data loading. It inspects Python projects read-only, recommends candidates for the target hardware, and records benchmark timings and validation verdicts in a local SQLite store.

**GPU and remote execution are off by default.** Recommendations leave `measured_speedup` unset until there is benchmark evidence. A candidate that passes G0–G3 without G4 domain evaluation remains a `provisional_candidate`. A speedup claim requires a matched baseline and an A/A repeatability check.

## Quickstart

### Build and inspect

Run these commands from a Linux or WSL shell with stable Rust, a native build toolchain, and Python 3.12. The worker package supports Python 3.10 and later. This walkthrough uses CPU PyTorch and the included synthetic workload.

```bash
git clone https://github.com/shadmanrahman1/GPU_COMPUTE_PILOT.git
cd GPU_COMPUTE_PILOT

python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e './python[dev]'

cargo build --locked --release -p pilot-cli
export PATH="$PWD/target/release:$PATH"

computepilot detect
computepilot doctor
computepilot inspect examples/vanilla-ddpm
computepilot recommend --target cpu --project examples/vanilla-ddpm --workload vanilla_ddpm --json
```

If your worker uses a different environment, set `COMPUTEPILOT_PYTHON` to its interpreter path. For GPU experiments, install a compatible PyTorch build and follow the [benchmark authorization and budget checks](docs/benchmark-protocol.md#step-1-freeze--pre-flight-authorization).

### Run the CPU benchmark

`full` mode runs a baseline, repeats the baseline to estimate A/A noise, and benchmarks the candidate. This example tests the channels-last memory layout on a small convolutional model. The JSON output includes both run IDs and `aa_noise.aa_noise_cv_pct`. Use the [benchmark protocol](docs/benchmark-protocol.md) for interleaved A/B trials and performance claims.

```bash
computepilot plan --workload benchmarks/synthetic/workload.toml --target cpu --techniques channels_last --output plan.json
computepilot benchmark --plan plan.json --mode full --json
```

Copy the run IDs and A/A coefficient of variation into the next commands. Validation records the gate verdict, and the report separates one-time compile overhead from steady-state measurements.

```bash
baseline_id='replace-with-baseline-run-id'
candidate_id='replace-with-candidate-run-id'
noise_cv='replace-with-aa-noise-cv-pct'

computepilot validate --run "$candidate_id" --baseline "$baseline_id" --plan plan.json --aa-noise-cv-pct "$noise_cv"
computepilot report --run "$candidate_id" --baseline "$baseline_id" --aa-noise-cv-pct "$noise_cv" --format markdown
```

The default database is `.computepilot/knowledge.sqlite`. Use `computepilot knowledge list` to inspect stored runs and `computepilot --help` to explore profiling, export, and receipt import.

## Connect an agent

Run `computepilot setup --agent codex` from the checkout to generate a stdio configuration. Use `antigravity`, `opencode`, or `claude-code` for the other supported clients. The generated configuration starts `computepilot mcp`. See the [integration guide](docs/agent-integration.md) for installation, client configuration, and skill routing.

| MCP tool | Purpose |
| --- | --- |
| `detect_environment` | Detect host hardware and resolve a target profile |
| `inspect_project` | Analyze Python source read-only |
| `recommend_optimizations` | Rank compatible candidates and explain exclusions |
| `plan_benchmark` | Freeze the workload, authorization, and budget |
| `run_benchmark` | Measure baseline, noise, candidate, or profile runs |
| `validate_candidate` | Check numerical parity, domain metrics, and measurement quality |
| `compare_and_report` | Compare results and produce an evidence report |
| `query_knowledge` | Search local evidence and optimization notes |
| `manage_run` | Inspect run status or cancel an active run |

## How it works

```mermaid
flowchart LR
    A["Engineers and coding agents"] --> B["CLI · MCP · Skills"]
    B --> C["Rust core"]
    C <--> D["Python / PyTorch worker"]
    C <--> E[("SQLite + FTS5")]
    D --> F["Local and WSL · CPU or opt-in GPU"]
    C --> G["Colab and Kaggle · export/import"]
```

The Rust core handles hardware detection, policy, benchmarks, and validation. It communicates with the Python worker over JSON and JSONL. Workloads can wrap an existing command or implement the PyTorch hooks in the [workload contract](docs/workload-harness-contract.md). Colab and Kaggle use offline bundles with SHA-256 integrity checks on imported receipts. Modal support exports an opt-in remote runner template.

## Documentation

| Start here | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Five layers, crate boundaries, and execution targets |
| [Benchmark protocol](docs/benchmark-protocol.md) | Matched baselines, A/A noise, interleaving, thermal drift, and evidence |
| [Numerical safety](docs/numerical-safety.md) | G0–G5 validation and precision tolerances |
| [Workload contract](docs/workload-harness-contract.md) | Existing commands and custom benchmark hooks |
| [Verification](docs/release-verification.md) | Local checks and the public CI workflows |
| [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) | Development practices and private vulnerability reporting |

ComputePilot V2 is licensed under [Apache 2.0](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for dependency attribution.
