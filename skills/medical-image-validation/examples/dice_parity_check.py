"""FP32-safe Dice score and clinical G4 parity gate check."""


def compute_binary_dice(pred_probs: list[float], target: list[int], threshold: float = 0.5, eps: float = 1e-6) -> float:
    if len(pred_probs) != len(target):
        raise ValueError("pred_probs and target length mismatch")
    tp = 0.0
    fp = 0.0
    fn = 0.0
    for p, t in zip(pred_probs, target):
        pred_bin = 1.0 if p >= threshold else 0.0
        tgt = 1.0 if t > 0 else 0.0
        tp += pred_bin * tgt
        fp += pred_bin * (1.0 - tgt)
        fn += (1.0 - pred_bin) * tgt
    return (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)


def check_clinical_g4_dice(baseline_dice: float, candidate_dice: float, max_drop: float = 0.002) -> tuple[bool, str]:
    delta = candidate_dice - baseline_dice
    if delta < -max_drop:
        return False, f"G4 FAIL: Dice dropped by {abs(delta):.5f} (limit {max_drop:.5f})"
    return True, f"G4 PASS: Dice delta {delta:+.5f}"


if __name__ == "__main__":
    base = compute_binary_dice([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0])
    cand = compute_binary_dice([0.88, 0.79, 0.12, 0.18], [1, 1, 0, 0])
    ok, msg = check_clinical_g4_dice(base, cand)
    print(f"base={base:.4f} cand={cand:.4f} -> {msg}")
    assert ok
