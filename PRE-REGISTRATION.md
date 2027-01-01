# PRE-REGISTRATION — bitplane-ternary 0.1.1 parity re-gate

Frozen at 2027-01-01T01:36:57Z, before the first `cargo test` of this
0.1.1 candidate, and before RESULTS.md was updated for this re-gate.
Kill text below is not retuned after measuring.

Scope: publication-status honesty for the live 0.1.0 crate, and a parity
re-gate against `ternary-engine-q32` 0.2.0. The 0.1.0 parity result stays
as a regression fixture.

Two-number law: every rate printed from this battery carries its
denominator.

## Oracles

- Live oracle: `ternary-engine-q32` 0.2.0, crates.io checksum
  `fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`.
- Regression oracle: `ternary-engine-q32` 0.1.0, crates.io checksum
  `81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac`.

Both are dev-dependencies only. Neither is linked into the library.

## Differential

Seed `0xB175EED001234567`, generator xorshift64, 100,000 pairs, the same
generator and case ladder already recorded in `seeds.json`. Each pair is
compared on matvec and projection.

The 0.1.0 fixture prints `100,000/100,000` only when every pair matched.
The 0.2.0 gate prints `N/N` with the measured matched count and the
declared case count.

## Goldens

The three shipped golden files stay the published bytes:

- `delta_slot_48_ternary`
- `matvec_ternary`
- `mlp` (dense Q8.24; no ternary data; recorded not-applicable, not claimed)

A golden mismatch against either oracle is a parity mismatch.

## Published tests

The 0.1.0 suite pins 31 names. 17 carry data that enters the ternary
kernel. 14 never reach it.

The 0.2.0 suite keeps those 31 names and adds four FNV negative-control
tests. Those four hash tests do not enter the ternary kernel. The
kernel-reaching set stays the same 17 names unless a 0.2.0 test is found
to feed the ternary kernel, in which case it is compared and any mismatch
is disclosed.

## Kills

A kill holds only when the observed comparison is bit-identical. A
mismatch is not repaired by relaxing semantics, changing a golden, or
dropping a case.

| ID | Procedure | Expected |
| --- | --- | --- |
| K1 | Re-run THE GATE against `ternary-engine-q32` 0.2.0: 3/3 goldens, the kernel-reaching published tests, and 100,000 seeded pairs. | Every kernel-reaching comparison is bit-identical. Print `0.2.0: N/N`. |
| K2 | Re-run the 0.1.0 regression fixture on the same 100,000 seeded pairs, and the same goldens. | Print `0.1.0: 100,000/100,000`. Goldens stay bit-identical. |

ANY parity mismatch stops the release.

If 0.2.0's additive wire, ring, or pull surface changes any
kernel-reaching byte, that is a finding to disclose. It is not tuned
away. The release stays stopped until the finding is recorded with both
numbers.

Kills registered: 2.

## Non-claims

This re-gate does not re-measure the 2026-12-30 throughput table.
The honest negatives stay: branchless control 0.54-0.57x, the density
claim correction, and one-shot decode+matvec 0.62-1.08x.
GPU legs stay `[design]`.
This lane does not publish 0.1.1.
