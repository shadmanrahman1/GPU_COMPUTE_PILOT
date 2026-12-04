# Third-Party Notices

ComputePilot V2 is licensed under the **Apache License, Version 2.0** (`LICENSE`).  
This document records third-party software dependencies and upstream architectural references used or acknowledged by ComputePilot V2.

---

## 1. Direct Rust Crate Dependencies

All workspace crate licenses are enforced in CI via `deny.toml` and `cargo-deny`.

| Crate | Workspace Requirement | License | Upstream Repository / Source |
|---|---|---|---|
| `rmcp` | `3.12` (locked `3.12.1`) | Apache-2.0 | `https://github.com/modelcontextprotocol/rust-sdk` |
| `nvml-wrapper` | `0.13` (locked `0.13.0`) | Apache-2.0 OR MIT | `https://github.com/rust-nvml/nvml-wrapper` |
| `rusqlite` (`bundled`) | `0.43` (locked `0.43.0`) | MIT (bundles SQLite: Public Domain) | `https://github.com/rusqlite/rusqlite` |
| `sysinfo` | `0.40` (locked `0.40.5`) | MIT | `https://github.com/GuillaumeGomez/sysinfo` |
| `rustpython-parser` | `0.4` (`default-features = false`, `num-bigint`) | MIT | `https://github.com/RustPython/Parser` |
| `clap` | `4.6` | Apache-2.0 OR MIT | `https://github.com/clap-rs/clap` |
| `tokio` | `1.54` | MIT | `https://github.com/tokio-rs/tokio` |
| `serde` / `serde_json` | `1.0` | Apache-2.0 OR MIT | `https://github.com/serde-rs/serde` |
| `schemars` | `1.2` | MIT | `https://github.com/GREsau/schemars` |
| `anyhow` / `thiserror` | `1.0` / `2.0` | Apache-2.0 OR MIT | `https://github.com/dtolnay/anyhow`, `thiserror` |
| `sha2` | `0.11` | Apache-2.0 OR MIT | `https://github.com/RustCrypto/hashes` |
| `chrono` | `0.4` | Apache-2.0 OR MIT | `https://github.com/chronotope/chrono` |
| `toml` | `1.2` | Apache-2.0 OR MIT | `https://github.com/toml-rs/toml` |
| `tracing` / `tracing-subscriber` | `0.1` / `0.3` | MIT | `https://github.com/tokio-rs/tracing` |
| `tempfile` | `3.27` | Apache-2.0 OR MIT | `https://github.com/Stebalien/tempfile` |
| `uuid` | `1.29` | Apache-2.0 OR MIT | `https://github.com/uuid-rs/uuid` |

Transitive Rust dependencies and their exact license metadata are tracked in `Cargo.lock` and audited via `cargo deny check` (including public-domain `CC0-1.0` build-dependency `tiny-keccak`; `LGPL-3.0-only` crates such as `malachite` are excluded).

---

## 2. Direct Python Worker Dependencies (`python/pyproject.toml`)

| Package | Requirement | License | Purpose |
|---|---|---|---|
| `torch` | `>=2.1` | BSD-3-Clause | PyTorch execution, profiling, AMP, `torch.compile`, and numerical validation |
| `numpy` | `>=1.24` | BSD-3-Clause | Deterministic RNG seeding and numerical array operations |
| `pydantic` | `>=2.0` | MIT | Structured JSON/JSONL protocol payload validation |
| `jsonschema` | `>=4.18` | MIT | Schema validation against `schemas/*.schema.json` |
| `pytest` (dev) | `>=7.4` | MIT | Worker unit and integration tests |

---

## 3. Upstream Architectural & Methodology References

The following permissively licensed open-source repositories informed ComputePilot V2's architectural design and benchmarking methodology (see `docs/upstream-audit.md` for audited `HEAD` SHAs):

- `cfregly/gpu-perf-tune` (MIT)
- `alibaba/atrex-kernel-agent` (Apache-2.0)
- `ScalingIntelligence/KernelBench` (MIT)
- `erkamyaman/rust-anything` (Apache-2.0 OR MIT)
- `EL4CTEO/fast-anything` (Apache-2.0 OR MIT)
- `morluto/rea` (MIT)
- `awslabs/slapo` (Apache-2.0)
- `pytorch/benchmark` (BSD-3-Clause)

---

## 4. Explicit Non-Inclusion Notice (`DO-NOT-COPY`)

- `ytfh44/gpu-optimize-skills` had no verified license at audited commit `1b3e6f0233879be4d59d1cce1f009ae56f87ad43`. No source code, skill text, documentation, or configuration from that repository is included in ComputePilot V2.
