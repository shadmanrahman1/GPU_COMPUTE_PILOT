/// Deterministic G1/G2 numerical parity evaluator for ComputePilot Rust migration.

#[derive(Debug, Clone, PartialEq)]
pub struct GateReport {
    pub gate: &'static str,
    pub passed: bool,
    pub detail: String,
}

pub fn evaluate_g1_g2(
    baseline: &[f64],
    candidate: &[f64],
    min_cosine: f64,
    max_rel_l2: f64,
) -> Result<Vec<GateReport>, &'static str> {
    if baseline.len() != candidate.len() {
        return Err("shape mismatch between baseline and candidate slices");
    }
    if !baseline.iter().all(|x| x.is_finite()) || !candidate.iter().all(|x| x.is_finite()) {
        return Ok(vec![GateReport {
            gate: "G1",
            passed: false,
            detail: "non-finite NaN or Inf value detected".to_string(),
        }]);
    }

    let g1 = GateReport {
        gate: "G1",
        passed: true,
        detail: "all outputs finite with matching length".to_string(),
    };

    let dot: f64 = baseline.iter().zip(candidate.iter()).map(|(a, b)| a * b).sum();
    let norm_a = baseline.iter().map(|a| a * a).sum::<f64>().sqrt();
    let norm_b = candidate.iter().map(|b| b * b).sum::<f64>().sqrt();
    let cosine = if norm_a == 0.0 || norm_b == 0.0 {
        if norm_a == norm_b { 1.0 } else { 0.0 }
    } else {
        dot / (norm_a * norm_b)
    };

    let diff_l2 = baseline
        .iter()
        .zip(candidate.iter())
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt();
    let denom = if norm_a > 0.0 { norm_a } else { 1e-12 };
    let rel_l2 = diff_l2 / denom;

    let g2_ok = cosine >= min_cosine && rel_l2 <= max_rel_l2;
    let g2 = GateReport {
        gate: "G2",
        passed: g2_ok,
        detail: format!("cos={cosine:.6}, rel_l2={rel_l2:.6}"),
    };

    Ok(vec![g1, g2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_close_vectors() {
        let base = [0.5, -1.2, 3.4, 0.8];
        let cand = [0.501, -1.198, 3.395, 0.802];
        let reports = evaluate_g1_g2(&base, &cand, 0.995, 2e-2).expect("same length");
        assert!(reports.iter().all(|r| r.passed));
    }

    #[test]
    fn rejects_nan_in_g1() {
        let base = [1.0, 2.0];
        let cand = [1.0, f64::NAN];
        let reports = evaluate_g1_g2(&base, &cand, 0.995, 2e-2).expect("same length");
        assert_eq!(reports[0].gate, "G1");
        assert!(!reports[0].passed);
    }
}
