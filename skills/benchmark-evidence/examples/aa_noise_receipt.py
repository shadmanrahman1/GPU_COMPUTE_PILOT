"""A/A noise-floor verifier and SHA-256 immutable measurement receipt builder."""

import hashlib
import json
import statistics


def summarize_ms(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    q1 = ordered[n // 4]
    q3 = ordered[(3 * n) // 4]
    return {
        "median_ms": round(statistics.median(ordered), 4),
        "p95_ms": round(ordered[p95_idx], 4),
        "iqr_ms": round(q3 - q1, 4),
        "n": n,
    }


def build_receipt(a1: list[float], a2: list[float], cand: list[float], gates_ok: bool) -> dict:
    s_a1 = summarize_ms(a1)
    s_a2 = summarize_ms(a2)
    s_c = summarize_ms(cand)

    aa_noise_pct = abs(s_a2["median_ms"] - s_a1["median_ms"]) / s_a1["median_ms"] * 100.0
    mde_pct = max(2.0, 2.0 * aa_noise_pct)
    speedup_pct = (s_a1["median_ms"] - s_c["median_ms"]) / s_a1["median_ms"] * 100.0

    if not gates_ok:
        verdict = "REJECTED_RULE_7"
    elif speedup_pct <= mde_pct:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "ACCEPTED"

    payload = {
        "receipt_version": "v2",
        "baseline_a1": s_a1,
        "baseline_a2": s_a2,
        "candidate": s_c,
        "aa_noise_pct": round(aa_noise_pct, 3),
        "mde_pct": round(mde_pct, 3),
        "speedup_pct": round(speedup_pct, 3),
        "gates_ok": gates_ok,
        "verdict": verdict,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["receipt_sha256"] = digest
    return payload


if __name__ == "__main__":
    rcpt = build_receipt(
        a1=[100.0, 101.0, 99.5, 100.5, 100.2],
        a2=[100.8, 100.1, 101.2, 99.9, 100.4],
        cand=[78.0, 77.5, 79.0, 78.2, 78.1],
        gates_ok=True,
    )
    print(json.dumps(rcpt, indent=2))
    assert rcpt["verdict"] == "ACCEPTED"
