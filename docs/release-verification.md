# Verifying ComputePilot V2

The repository includes a synthetic CPU workload and automated tests for the Rust CLI, MCP stdio server, and Python worker. Start with the [README setup](../README.md#build-and-inspect), then run the checks from the repository root with the same Python environment active.

```bash
bash tests/run_e2e.sh
cargo deny check
```

`cargo deny check` requires a separate installation of `cargo-deny`. The test script checks formatting, runs Clippy with warnings treated as errors, and runs the Rust and Python suites.

The current dependency audit fails on the unmaintained status of `chrono`. The RustSec advisory lists no patched version. [RUSTSEC-2026-0543](https://rustsec.org/advisories/RUSTSEC-2026-0543)

| Check | What it exercises |
| --- | --- |
| Rust workspace tests | Policy defaults, hardware profile resolution, evidence storage, and benchmark and validation controllers |
| CLI and MCP integration tests | Diagnostics, a CPU benchmark and validation, report generation, bundle receipt import, and live MCP JSON-RPC |
| Python worker tests | Harness loading, profiling, measurement, validation, and environment adapters |
| GitHub Actions | The local suites plus schema, configuration, policy, and dependency checks |

The [CPU quickstart](../README.md#run-the-cpu-benchmark) exercises the public workflow using bundled code and synthetic inputs. To review a candidate, keep the plan, baseline and candidate run IDs, A/A noise estimate, and validation verdict together. Apply the [benchmark protocol](benchmark-protocol.md) to evaluate any speedup against the measured noise and correctness gates.
