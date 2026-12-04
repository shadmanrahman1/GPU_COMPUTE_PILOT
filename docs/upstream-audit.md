# ComputePilot V2 — Upstream Repository Audit & Name-Availability Check

**Audit Date:** 2026-12-04 (UTC)  
**Target License (ComputePilot V2):** Apache License 2.0 (`LICENSE`)  
**Verification Method:** Live `git ls-remote --symref <repo> HEAD` for HEAD commit SHAs and default branches; live HTTP fetches of root `LICENSE*` / manifest files (`raw.githubusercontent.com`) and registry/API endpoints (`crates.io`, `pypi.org`, `github.com`, `api.github.com`).

> **License Hygiene Policy:** Any upstream repository lacking an explicit OSI-approved license at `HEAD` is classified as **DO-NOT-COPY**. ComputePilot V2 does not copy code, prompts, skills text, or assets from any `DO-NOT-COPY` repository.

---

## 1. Upstream Repository Audit (11 Repositories)

| # | Repository | Default Branch | Live `HEAD` Commit SHA | License Status (Observed) | Reuse Decision | Scope / Notes |
|---:|---|---|---|---|---|---|
| 1 | [`cfregly/gpu-perf-tune`](https://github.com/cfregly/gpu-perf-tune) | `main` | `25d74d031732e2f76d30a43e44c3434b588f06b3` | **MIT** (`LICENSE` at root) | **Pattern / Architecture Reference** | Reference for GPU performance tuning workflows and CLI/agent ergonomics; no code copied verbatim. |
| 2 | [`alibaba/atrex-kernel-agent`](https://github.com/alibaba/atrex-kernel-agent) | `main` | `e09aea9a1c888171d188559398e9d9ebe5b9eadf` | **Apache-2.0** (`LICENSE` at root) | **Pattern / Architecture Reference** | Reference for agent-driven GPU kernel optimization loop and hardware-aware evaluation concepts. |
| 3 | [`ScalingIntelligence/KernelBench`](https://github.com/ScalingIntelligence/KernelBench) | `main` | `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` | **MIT** (`LICENSE` at root; `pyproject.toml` `kernelbench`) | **Pattern / Architecture Reference** | Reference for fast-and-correctness-gated GPU benchmarking methodology (`fast_p` framing, numerical correctness checks). |
| 4 | [`ytfh44/gpu-optimize-skills`](https://github.com/ytfh44/gpu-optimize-skills) | `main` | `1b3e6f0233879be4d59d1cce1f009ae56f87ad43` | **Unverified** (no `LICENSE`, `LICENSE.md`, `LICENSE.txt`, or `COPYING` found at repo root) | **DO-NOT-COPY** | **Strict exclusion.** No code, skill prose, references, or examples copied. ComputePilot V2 skills under `skills/` are authored independently. |
| 5 | [`erkamyaman/rust-anything`](https://github.com/erkamyaman/rust-anything) | `main` | `ed5795afd300672b7e4f6ba1374d00ce6ebd1d73` | **Apache-2.0 OR MIT** (`LICENSE-APACHE` + `LICENSE-MIT` at root; `Cargo.toml` `rust-anything 5.1.1`) | **Pattern / Architecture Reference** | Reference for incremental Rust migration and recorded-behavior parity gating (`rust-migration` skill concepts). |
| 6 | [`EL4CTEO/fast-anything`](https://github.com/EL4CTEO/fast-anything) | `main` | `37d3e1692827eb116ac5af0013b2e36578bbf04a` | **Apache-2.0 OR MIT** (`LICENSE-APACHE` + `LICENSE-MIT` at root; `Cargo.toml` `fast-anything 1.5.1`) | **Pattern / Architecture Reference** | Reference for hotspot-first optimization and equivalence-verified hot-path replacement workflow. |
| 7 | [`morluto/rea`](https://github.com/morluto/rea) | `main` | `4173462fb0dbd4799626b8486b5e93f77bb140a7` | **MIT** (`LICENSE` at root; `package.json` `rea-agents 7.0.0`, `"license": "MIT"`) | **Pattern / Architecture Reference** | Reference for dual CLI + MCP server parity and agent-native progressive inspection architecture. |
| 8 | [`awslabs/slapo`](https://github.com/awslabs/slapo) | `main` | `d659eddcec58e894381beca3a81dac9b6f573228` | **Apache-2.0** (`LICENSE` at root; `setup.py` `SPDX-License-Identifier: Apache-2.0`) | **Pattern / Architecture Reference** | Reference for schedule-based PyTorch model optimization primitives without mutating mathematical semantics. |
| 9 | [`pytorch/benchmark`](https://github.com/pytorch/benchmark) | `main` | `286c93a5a7995a63b162d47de60b2650d2e4dd88` | **BSD-3-Clause** (`LICENSE` at root; `setup.py` `torchbench 0.1`) | **Pattern / Architecture Reference** | Reference for standardized PyTorch model benchmark harnesses, warmup/timing separation, and metric reporting. |
| 10 | [`modelcontextprotocol/rust-sdk`](https://github.com/modelcontextprotocol/rust-sdk) | `main` | `372577232ebb7402d6de132cb3c8e26a7f5cf483` | **Apache-2.0** (`LICENSE` notes MIT-to-Apache-2.0 transition with all new contributions Apache-2.0; root `Cargo.toml` declares `license = "Apache-2.0"`, `rmcp 3.12.1`) | **Direct Crate Dependency** | Used directly as `rmcp = { version = "3.12", features = ["server", "transport-io"] }` (resolved `3.12.1` in `Cargo.lock`) in `crates/pilot-mcp`. |
| 11 | [`rust-nvml/nvml-wrapper`](https://github.com/rust-nvml/nvml-wrapper) | `main` | `2ae841e894b785f97c72a444b15542c6b53de698` | **Apache-2.0 OR MIT** (`LICENSE-APACHE` + `LICENSE-MIT` at root) | **Direct Crate Dependency** | Used directly as `nvml-wrapper = "0.13"` (resolved `0.13.0` in `Cargo.lock`) in `crates/pilot-hardware` for NVIDIA GPU telemetry. |

---

## 2. Live `computepilot` Name-Availability Check

| Registry / Platform | Query URL | Observed Result (2026-12-04) | Availability Assessment |
|---|---|---|---|
| **crates.io** (`computepilot`) | `https://crates.io/api/v1/crates/computepilot` | `HTTP 404: Not Found` | **Available** on crates.io (`pilot-core` also returned `HTTP 404: Not Found`). |
| **PyPI** (`computepilot`) | `https://pypi.org/pypi/computepilot/json` | `HTTP 404: Not Found` | **Available** on PyPI (`computepilot-worker` also returned `HTTP 404: Not Found`). |
| **GitHub Org/User** (`computepilot`) | `https://github.com/computepilot` | `HTTP 404: Not Found` (Note: `api.github.com/users/computepilot` returned `HTTP 403: rate limit exceeded`; direct web URL returned `404`) | **Available** as a GitHub org/user handle at time of check. |
| **GitHub Repo** (`computepilot/computepilot`) | `https://github.com/computepilot/computepilot` | `HTTP 404: Not Found` | **Available** at `computepilot/computepilot`. |
| **GitHub Repo Name Search** (`computepilot in:name`) | `https://api.github.com/search/repositories?q=computepilot+in:name` | `HTTP 200`, `total_count: 3`: `Walkerbettym/ComputePilot`, `matthewygf/ComputePilot`, `devsingh1995/computepilot` | Three unrelated repositories with `ComputePilot` / `computepilot` in their names exist under personal user accounts; namespace `computepilot/computepilot` is unoccupied. |

---

## 3. Compliance Summary

1. **Audited Upstream Dependencies:** Among the 11 audited upstream repositories above, only `modelcontextprotocol/rust-sdk` (`rmcp`, Apache-2.0) and `rust-nvml/nvml-wrapper` (`nvml-wrapper`, Apache-2.0 OR MIT) are consumed as direct Rust crate dependencies (alongside standard permissive crates.io dependencies listed in `THIRD_PARTY_NOTICES.md`). `rustpython-parser` is configured with `default-features = false` (`num-bigint`, MIT/Apache-2.0) to exclude `malachite` (`LGPL-3.0-only`), and `deny.toml` permits `CC0-1.0` solely for the public-domain `tiny-keccak` build-dependency.
2. **Unlicensed Upstream Exclusion:** `ytfh44/gpu-optimize-skills` had no verifiable license at commit `1b3e6f0233879be4d59d1cce1f009ae56f87ad43` and is permanently marked **DO-NOT-COPY**.
3. **CI Enforcement:** `.github/workflows/security.yml` runs `cargo deny check` against `deny.toml` on pushes, pull requests, and weekly schedules to prevent incompatible licenses or unvetted crates from entering the dependency tree.
