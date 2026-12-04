# Safety & Python-Rust Parity Checklist

1. **NaN & Inf Handling**:
   - Python `math.isfinite` vs Rust `f64::is_finite`: explicitly reject `NaN`/`Inf` before comparisons (`partial_cmp` returns `None` on `NaN` in Rust!).
2. **Median & Quantile Parity**:
   - Match exact even/odd median interpolation and quantile indexing with the Python baseline implementation.
3. **Canonical Receipt Hashing**:
   - Sort JSON keys deterministically (`serde_json` with `BTreeMap` or fixed struct field order matching canonical spec) so SHA-256 digests match across Python and Rust.
4. **Zero-Panic Library Code**:
   - Return `Result<T, E>` in `pilot-*` library crates; reserve `.unwrap()` only for `#[cfg(test)]`.
