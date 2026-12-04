#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export COMPUTEPILOT_PYTHON="${COMPUTEPILOT_PYTHON:-$(command -v python3)}"

cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
PYTHONPATH="$ROOT_DIR/python${PYTHONPATH:+:$PYTHONPATH}" "$COMPUTEPILOT_PYTHON" -m pytest python/tests
