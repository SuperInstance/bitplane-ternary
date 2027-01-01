# Changelog

## 0.1.1

- Record that 0.1.0 is live on crates.io. The spike prose that said
  `publish = false` and "nothing released" was publication-stale.
- Re-gate parity against `ternary-engine-q32` 0.2.0. Measured:
  `0.2.0: 100000/100000`, kernel-reaching published tests `17/17`.
- Keep the 0.1.0 oracle as a regression fixture and print both
  denominators. Measured: `0.1.0: 100000/100000`.
- Keep the spike's honest negatives: branchless control 0.54-0.57x,
  the density claim correction, and one-shot decode+matvec 0.62-1.08x.
- Public API, verdicts, wire codes, and goldens are unchanged.
- This lane does not publish 0.1.1. Root gates and publishes.
