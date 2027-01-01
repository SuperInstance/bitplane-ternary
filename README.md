# bitplane-ternary

A dual-bitplane SWAR ternary kernel that computes the same matvec and
projection bits as the published `ternary-engine-q32` oracle, on the same
terms the estate already uses for embedded work: `#![no_std]`,
`#![forbid(unsafe_code)]`, zero runtime dependencies, edition 2021, MSRV
1.70.

`bitplane-ternary` 0.1.0 is live on crates.io
([verified-by-fetch], checksum
`49d19853aceeb161f96b7abd15009ee7ff408e8e0ca6f03df8f79c7b9aa495e7`,
published 2027-01-01T00:10:41Z). This tree is the 0.1.1 candidate. This
lane does not publish it. Root gates and publishes.

The 0.1.0 README still said the crate was an unpublished spike. That
sentence was stale. The honest negatives from that spike stay.

**What this crate decides.** Given a ternary weight vector `w` and a Q32.32
input vector `x`, it computes `sum_i w_i * x_i` exactly: checked
arithmetic, typed overflow, no silent wrap. The parity harness compares
those bits with the published oracle. A lane cannot be both `+1` and `-1`.

```rust
use bitplane_ternary::{masked_dot, BitPlane};

let plane = BitPlane::from_weights(&[1, -1, 0, 1]).unwrap();
assert_eq!(masked_dot(&plane, 0b1111), 1);
assert!(BitPlane::new(0b1010, 0b0010).is_none());
```

## The representation

A ternary vector `w in {-1, 0, +1}^K` is stored as **two disjoint 64-bit
masks per 64 lanes**:

- `pos` -- the lane is `+1`
- `neg` -- the lane is `-1`
- neither bit set -- the lane is `0`

Two disjoint masks give exactly three states per lane, which is exactly what a
trit has. The published crate's 2-bit packing (`00 = 0`, `01 = +1`,
`10 = -1`, `11 = reserved`) has four states, and the fourth one -- the
reserved code -- is **not a trit**: the published `matvec` reads it as weight
0 while its `mag_word` counts it as non-zero. This crate does not paper over
that; see *Reserved code* below.

### The invariant is typed, not asserted

`BitPlane` keeps both masks private. The only ways to build one --
`BitPlane::new`, `BitPlane::try_new`, `BitPlane::from_weights` -- refuse
overlapping masks, and the only mutator (`TernaryVec::set_lane`) clears both
bits of a lane before setting one. After construction, `pos & neg == 0`
holds because the type cannot be built any other way.

### The signed-popcount identity

For a 0/1 selector mask `x` over the same 64 lanes:

```text
sum_i w_i * x_i  =  popcount(pos & x) - popcount(neg & x)
                 =  2 * popcount(pos & x) - popcount((pos | neg) & x)
```

A 64-lane integer dot product costs four instructions and one popcount, with
no per-lane branch: `swar::masked_dot`.

## Exactness policy

- The **accumulator path** (`swar::matvec_exact`, `swar::project_exact`) is
  checked and exact. A total outside the i64 range returns
  `AccumError::Overflow` instead of wrapping.
- The **Q32 scalar ops** (`q32::Q32::add_frac`, `sub_frac`, `mul`) mirror
  the published crate's wrapping semantics bit for bit. The library's own
  accumulate path never calls them.

The published crate's `add_frac(f)` / `sub_frac(f)` are exactly the 64-bit
`wrapping_add` / `wrapping_sub` of the zero-extended addend. This crate
verifies that by brute force (`tests/props.rs::accumulator_is_mod_2_64`).

### Which order-independence formulation is certified

> **Certified [proved by brute force, 2026-12-30]:** the published crate's
> `matvec` output is a function of the **multiset** of `(trit, input)` terms
> only. Permuting the terms leaves the output bit-identical. Verified in 600
> cases x 8 permutations.
>
> The same property is verified for this crate's checked accumulator.
>
> **Certified at the accumulator level, including the wrapping regime:** the
> published accumulator's order-independence is brute-forced over values that
> cross `2^64`. A matvec over `u32` inputs cannot reach that regime. The
> wrap regime is certified where it is reachable, and the matvec-level parity
> is certified in the no-wrap regime.

The two paths agree exactly whenever `|S| < 2^63`. The single point of
divergence is `|S| > i64::MAX`, where this crate returns
`AccumError::Overflow` and the published crate returns a wrapped value.

## Reserved code 11

| path | code 11 |
|---|---|
| published `matvec` | contributes 0 |
| published `mag_word` | counts as **non-zero** |
| `encode::decode` (strict) | typed error `DecodeError::ReservedCode` |
| `encode::decode_lenient` | read as the zero trit (matches `matvec`) |

```text
published_mag(word) == plane_nonzero_count + reserved_count
```

## What is inside

- `plane` -- `BitPlane` and `TernaryVec`.
- `encode` -- SWAR conversion between the published 2-bit packed words and
  the bitplanes. `decode`, `decode_lenient`, `decode_into`, `encode`.
- `swar` -- `masked_dot`, `matvec_exact`, `matvec_exact_lane`,
  `matvec_alpha_exact`, and `project_exact`.
- `q32` -- a two-limb Q32.32 mirror of the published crate's semantics.

The public API, verdicts, wire codes, and goldens are the 0.1.0 surface.

## Parity verdict

The live oracle is `ternary-engine-q32` 0.2.0. The 0.1.0 oracle stays as a
regression fixture. The 0.1.1 re-gate printed both denominators
[measured, 2027-01-01]:

- `0.1.0: 100000/100000`
- `0.2.0: 100000/100000`

Goldens stayed bit-identical: 3/3 against 0.2.0, and the delta-slot and
matvec goldens against the 0.1.0 fixture. The `mlp` golden is dense Q8.24
and is recorded not-applicable. Kernel-reaching published tests:
`17/17`. The 0.2.0 suite accounts for `35/35` names; 18 never enter the
ternary kernel.

The 0.2.0 release is additive: wire, ring, and pull. Before the run, the
kernel-reaching sources `ternary.rs`, `q32.rs`, `delta_slot.rs`, and
`hash.rs`, and the three golden files, were byte-identical to 0.1.0 on
the fetched crates [measured by file compare, 2027-01-01]. The run is
the authority: every kernel-reaching comparison stayed bit-identical.
K1 and K2 held. No mismatch was found, so the pre-registered stop did
not fire. This lane does not publish 0.1.1.

The 0.1.0 gate, kept as the regression record: 3/3 shipped goldens, 17/17
kernel-reaching published tests, and 100,000/100,000 seeded pairs.

## Honest negatives, kept

These figures are the 2026-12-30 measurement on this machine. This 0.1.1
pass does not re-measure them. [measured, prior run]

- Steady-state skip-zero SWAR matvec: 1.59x / 2.09x / 1.96x / 2.09x at
  32 / 64 / 256 / 1024 trits, ratio published_ns / bitplane_ns.
- Branchless per-lane control: **0.54-0.57x**. Slower than the published
  scalar path.
- One-shot decode+matvec: **0.62-1.08x**. The decode has to be amortised.
- Density: the dual bitplane and the published 2-bit packing are the **same
  density**, 2 bits/trit, 0.25 B/trit. The 16x saving is against dense
  f32 / Q32.32 activations, a saving the published crate already has. A
  claim of "16x versus the published crate" would be false, and is not made.

## House gates

```text
#![forbid(unsafe_code)]                      in src/lib.rs
#![no_std] + extern crate alloc              yes
zero third-party runtime dependencies         yes
ternary-engine-q32 = "=0.2.0" (dev only)     live oracle
ternary-engine-q32 0.1.0 (dev, renamed)      regression fixture
edition 2021, rust-version 1.70              inherited
0.1.0 on crates.io                           published
0.1.1                                        candidate; this lane does not publish
```

## Certified / measured / [design]

- **Certified** (in-crate, reproducible): the parity harness, the
  `mod 2^64` accumulator lemma, the order-independence property, the
  signed-popcount identity, the typed disjointness invariant, and the
  reserved-code semantics.
- **Measured**: the 2026-12-30 throughput table in `RESULTS.md`, and the
  0.1.1 parity re-gate: `0.1.0: 100000/100000` and
  `0.2.0: 100000/100000`.
- **[design]**: the GPU legs. This crate is the CPU/no_std portable lane
  only. Nothing measured here transfers to the GPU without a separate
  measurement.

## Reproducing

```bash
cargo test --locked
cargo +1.70.0 test --locked
cargo +1.101.0 clippy --all-targets -- -D warnings
cargo fmt --check
```

## Licence

MIT OR Apache-2.0.
