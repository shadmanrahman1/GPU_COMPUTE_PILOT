"""Tests for JSON/JSONL stdin/stdout protocol, auth/budget guards, secret redaction, CLI, and command harness."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from computepilot_worker.harness import ZeroTouchCommandHarness, load_harness
from computepilot_worker.protocol import process_request, redact_obj, redact_secrets, serve_stdin

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_secret_redaction_strings_and_objects() -> None:
    raw = "Using api_key=super_secret_123456 and sk-ant-abcdefghijklmnopqrstuvwxyz1234 and ghp_0123456789abcdef0123456789abcdef0123"
    redacted = redact_secrets(raw)
    assert "super_secret_123456" not in redacted
    assert "sk-ant-" not in redacted
    assert "ghp_" not in redacted
    assert "[REDACTED]" in redacted

    obj = {
        "api_key": "my_secret_key_999",
        "nested": ["Bearer abcdefghijklmnopqrstuvwx", "ok_value"],
    }
    clean = redact_obj(obj)
    assert clean["api_key"] == "[REDACTED]"
    assert clean["nested"][0] == "[REDACTED]"
    assert clean["nested"][1] == "ok_value"


def test_protocol_probe_redaction_and_error_handling() -> None:
    resp = process_request({"request_id": "req-1", "action": "probe", "payload": {}})
    assert resp["request_id"] == "req-1"
    assert resp["ok"] is True
    assert resp["error"] is None
    assert "torch_version" in resp["result"]
    assert "channels_last" in resp["result"]["supported_techniques"]

    # request_id containing secret must be redacted
    sec_req = process_request({"request_id": "req-sk-ant-abcdefghijklmnopqrstuvwxyz1234", "action": "unknown", "payload": {}})
    assert "sk-ant-" not in sec_req["request_id"]
    assert "[REDACTED]" in sec_req["request_id"]

    bad = process_request({"request_id": "req-2", "action": "unknown_action", "payload": {}})
    assert bad["request_id"] == "req-2"
    assert bad["ok"] is False
    assert bad["result"] is None
    assert bad["error"]["code"] == "INVALID_REQUEST"

    missing = process_request({"request_id": "req-3", "action": "benchmark", "payload": {}})
    assert missing["ok"] is False
    assert missing["error"]["code"] == "MISSING_FIELD"


def test_protocol_gpu_authorization_and_nonfinite_json() -> None:
    wl = str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py")

    # Explicit CUDA without gpu_authorized fails closed with GPU_NOT_AUTHORIZED
    denied = process_request(
        {
            "request_id": "gpu-deny-1",
            "action": "benchmark",
            "payload": {"workload": wl, "device": "cuda", "gpu_authorized": False, "max_duration_sec": 30},
        }
    )
    assert denied["ok"] is False
    assert denied["error"]["code"] == "GPU_NOT_AUTHORIZED"

    # CUDA with gpu_authorized=True but missing/zero max_duration_sec fails closed
    denied_budget = process_request(
        {
            "request_id": "gpu-deny-2",
            "action": "benchmark",
            "payload": {"workload": wl, "device": "cuda", "gpu_authorized": True},
        }
    )
    assert denied_budget["ok"] is False
    assert denied_budget["error"]["code"] == "GPU_NOT_AUTHORIZED"

    # device='auto' with gpu_authorized=False forces CPU cleanly
    auto_cpu = process_request(
        {
            "request_id": "auto-cpu-1",
            "action": "benchmark",
            "payload": {
                "workload": wl,
                "device": "auto",
                "gpu_authorized": False,
                "warmup_steps": 1,
                "steps": 2,
            },
        }
    )
    assert auto_cpu["ok"] is True
    assert auto_cpu["result"]["peak_vram_allocated_mb"] is None

    # Non-finite float sanitization via serve_stdin (allow_nan=False)
    nan_in = io.StringIO(
        json.dumps(
            {
                "request_id": "nan-test",
                "action": "probe",
                "payload": {},
            }
        )
    )
    nan_out = io.StringIO()
    assert serve_stdin(nan_in, nan_out) == 0
    assert "NaN" not in nan_out.getvalue()

    # CUDA with gpu_authorized=True and max_duration_sec > 0 but missing/negative/NaN max_cost_usd fails closed
    missing_cost = process_request(
        {
            "request_id": "gpu-deny-cost-missing",
            "action": "benchmark",
            "payload": {"workload": wl, "device": "cuda", "gpu_authorized": True, "max_duration_sec": 30},
        }
    )
    assert missing_cost["ok"] is False
    assert missing_cost["error"]["code"] == "GPU_NOT_AUTHORIZED"

    neg_cost = process_request(
        {
            "request_id": "gpu-deny-cost-neg",
            "action": "benchmark",
            "payload": {
                "workload": wl,
                "device": "cuda",
                "gpu_authorized": True,
                "max_duration_sec": 30,
                "max_cost_usd": -1.0,
            },
        }
    )
    assert neg_cost["ok"] is False
    assert neg_cost["error"]["code"] == "INVALID_REQUEST"

    # Non-finite JSON constants (NaN / Infinity) on INPUT must be cleanly rejected
    nan_raw = '{"request_id": "nan-in-1", "action": "probe", "payload": {"max_cost_usd": NaN}}'
    nan_resp = process_request(nan_raw)
    assert nan_resp["ok"] is False
    assert nan_resp["error"]["code"] == "INVALID_REQUEST"

    inf_in = io.StringIO('{"request_id": "inf-in-1", "action": "probe", "payload": {"max_duration_sec": Infinity}}')
    inf_out = io.StringIO()
    assert serve_stdin(inf_in, inf_out) == 1
    inf_parsed = json.loads(inf_out.getvalue().strip())
    assert inf_parsed["ok"] is False
    assert inf_parsed["error"]["code"] == "INVALID_REQUEST"

    # Budget timeout enforced
    t_out = process_request(
        {
            "request_id": "timeout-1",
            "action": "benchmark",
            "payload": {
                "workload": wl,
                "device": "cpu",
                "max_duration_sec": 0.0001,
                "warmup_steps": 1,
                "steps": 2,
            },
        }
    )
    assert t_out["ok"] is False
    assert t_out["error"]["code"] == "TIMEOUT"


def test_serve_stdin_single_json_and_jsonl() -> None:
    single_in = io.StringIO(json.dumps({"request_id": "s1", "action": "probe", "payload": {}}))
    single_out = io.StringIO()
    rc = serve_stdin(single_in, single_out)
    assert rc == 0
    parsed = json.loads(single_out.getvalue().strip())
    assert parsed["request_id"] == "s1"
    assert parsed["ok"] is True

    jsonl_in = io.StringIO(
        json.dumps({"request_id": "j1", "action": "probe", "payload": {}})
        + "\n"
        + json.dumps(
            {
                "request_id": "j2",
                "action": "benchmark",
                "payload": {
                    "workload": str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py"),
                    "technique": "baseline",
                    "device": "cpu",
                    "warmup_steps": 1,
                    "steps": 3,
                },
            }
        )
        + "\n"
    )
    jsonl_out = io.StringIO()
    rc2 = serve_stdin(jsonl_in, jsonl_out)
    assert rc2 == 0
    lines = [json.loads(line) for line in jsonl_out.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["request_id"] == "j1"
    assert lines[1]["request_id"] == "j2"
    assert lines[1]["result"]["status"] == "completed"


def test_cli_subprocess_stdin_roundtrip() -> None:
    req = json.dumps({"request_id": "cli-1", "action": "probe", "payload": {}})
    proc = subprocess.run(
        [sys.executable, "-m", "computepilot_worker", "--stdin-json"],
        input=req,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0
    resp = json.loads(proc.stdout.strip())
    assert resp["request_id"] == "cli-1"
    assert resp["ok"] is True

    # CLI direct invocation refuses CUDA without --gpu-authorized
    deny_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "computepilot_worker",
            "benchmark",
            "--workload",
            str(REPO_ROOT / "benchmarks" / "synthetic" / "tensor_workload.py"),
            "--device",
            "cuda",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert deny_proc.returncode != 0
    assert "GPU_NOT_AUTHORIZED" in deny_proc.stderr


def test_zero_touch_command_harness_allowlist_env_scrub_and_path_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-host-leak-0123456789")
    monkeypatch.setenv("COMPUTEPILOT_SEED", "42")

    script = tmp_path / "print_env.py"
    script.write_text(
        "import os\n"
        "print('token=secret_abc123456789')\n"
        "print('OPENAI=' + os.environ.get('OPENAI_API_KEY', 'MISSING'))\n"
        "print('SEED=' + os.environ.get('COMPUTEPILOT_SEED', 'MISSING'))\n",
        encoding="utf-8",
    )

    harness = ZeroTouchCommandHarness(timeout_sec=5.0)
    res = harness.run([sys.executable, str(script)])
    assert res["ok"] is True
    assert res["exit_code"] == 0
    assert res["wall_clock_sec"] >= 0.0
    assert "secret_abc123456789" not in res["stdout"]
    assert "[REDACTED]" in res["stdout"]
    assert "OPENAI=MISSING" in res["stdout"]
    assert "SEED=42" in res["stdout"]

    # Inline -c / -e rejected unless explicitly allowlisted
    with pytest.raises(PermissionError):
        harness.run([sys.executable, "-c", "print(1)"])
    with pytest.raises(PermissionError):
        harness.run([sys.executable, "-uc", "print(1)"])

    with pytest.raises(PermissionError):
        harness.run(["bash", "-c", "echo nope"])

    with pytest.raises(ValueError):
        harness.run("python script.py; rm -rf /")

    sleep_script = tmp_path / "sleep_script.py"
    sleep_script.write_text("import time\ntime.sleep(0.5)\n", encoding="utf-8")
    t_res = harness.run([sys.executable, str(sleep_script)], timeout_sec=0.05)
    assert t_res["timed_out"] is True
    assert t_res["ok"] is False

    # load_harness rejects Track_A and outside-root paths
    with pytest.raises(PermissionError):
        load_harness("/mnt/f/Skill_WORK/CODE/Track_A/train.py")
    with pytest.raises(PermissionError):
        load_harness(str(tmp_path / "outside.py"))
