"""Lightweight G0-G2 numerical parity checker (pure Python fallback if PyTorch absent)."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    detail: str


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


def evaluate_g1_g2(baseline: list[float], candidate: list[float], min_cos: float = 0.995, max_rel_l2: float = 2e-2) -> list[GateResult]:
    if len(baseline) != len(candidate):
        return [GateResult("G1", False, f"Shape mismatch: {len(baseline)} vs {len(candidate)}")]
    if not all(math.isfinite(x) for x in candidate):
        return [GateResult("G1", False, "Non-finite NaN/Inf value detected")]
    g1 = GateResult("G1", True, "All outputs finite with matching shape")

    cos = cosine_similarity(baseline, candidate)
    diff_l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(baseline, candidate)))
    base_l2 = math.sqrt(sum(x * x for x in baseline)) or 1e-12
    rel_l2 = diff_l2 / base_l2
    g2_ok = (cos >= min_cos) and (rel_l2 <= max_rel_l2)
    g2 = GateResult("G2", g2_ok, f"cos={cos:.6f} (min={min_cos}), rel_l2={rel_l2:.6f} (max={max_rel_l2})")
    return [g1, g2]


if __name__ == "__main__":
    ref = [0.5, -1.2, 3.4, 0.8]
    cand = [0.501, -1.198, 3.395, 0.802]
    for res in evaluate_g1_g2(ref, cand):
        print(f"{res.gate}: {'PASS' if res.passed else 'FAIL'} - {res.detail}")
