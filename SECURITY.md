# Security Policy

## 1. Core Security Model

ComputePilot V2 is designed around **default-deny execution**, **process isolation**, **secret redaction**, and **scientific protocol immutability**:

1. **Default-Deny GPU & Remote Execution:**
   - All policies (`policies/default.toml`, `policies/research-strict.toml`, `policies/cpu-only.toml`) and all environment profiles (`profiles/environments/*.toml`) set `authorize_gpu = false` / `gpu_authorized_default = false` and `allow_remote_execution = false`.
   - Paid remote runners (such as `modal`) require explicit user opt-in, GPU authorization, and hard `max_duration_sec` / `max_cost_usd` budget caps.
2. **Subprocess & Command Allowlisting (`pilot-runner` & `ZeroTouchCommandHarness`):**
   - Shell execution is disabled (`shell = false`); commands or arguments containing shell metacharacters (`;`, `&`, `|`, `` ` ``, `$`, `>`, `<`, newlines) are rejected (`disallow_shell_injection = true`).
   - Only allowlisted Python executables (`python`, `python3`, `.venv/bin/python`, `.venv/bin/python3`) and allowlisted worker module entrypoints (`computepilot_worker`, `computepilot_worker.{__main__,profiler,benchmark,validation}`, invoked via `python -m computepilot_worker`) may run.
   - Environment variables forwarded to worker subprocesses are restricted to `allowed_env_vars` in policy files.
3. **Secret Redaction & Bundle Hygiene:**
   - Logs and evidence payloads are scrubbed by policy regex patterns (`[REDACTED]`) for API keys, bearer tokens, GitHub PATs, Hugging Face tokens, and AWS keys.
   - Colab and Kaggle export-import bundles enforce `disallow_secret_embedding_in_bundle = true` and `protect_credentials = true`.
4. **Read-Only Protected Paths:**
   - `eval/**`, `datasets/**`, `data/**`, `checkpoints/**`, `policies/**`, `schemas/**`, and model weight artifacts (`*.pt`, `*.pth`, `*.safetensors`) are protected from optimization mutations (`enforce_protected_paths = true`).
5. **CI Supply-Chain Enforcement (`.github/workflows/security.yml`):**
   - `cargo deny check` validates crate licenses (`deny.toml`), security advisories, and banned dependencies.
   - Automated policy/secret checks verify default-deny flags and scan tracked files for leaked credentials.

---

## 2. Supported Versions

| Version | Security Support |
|---|---|
| `0.2.x` (`main`) | Active support |

---

## 3. Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities, credential-leak vectors, or sandbox/allowlist bypasses.

Instead:
- Use GitHub Private Vulnerability Reporting on the repository's **Security** tab (if enabled), or
- Contact the maintainers privately with reproduction steps, affected crate/module (`crates/pilot-*` or `python/computepilot_worker/`), and potential impact.

We will acknowledge reports within 72 hours and coordinate a fix and advisory before public disclosure.
