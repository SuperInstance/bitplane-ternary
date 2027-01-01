# bitplane-ternary

A dual-bitplane SWAR ternary kernel that is **bit-identical** to the published
`ternary-engine-q32` 0.1.0 matvec and projection reductions, on the same
terms the estate already uses for embedded work: `#![no_std]`,
`#![forbid(unsafe_code)]`, zero runtime dependencies, edition 2021, MSRV
1.70.

First artifact of the algebraic-AI program
(`.research-cache/algebraic-ai/PROGRAM-QWEN.md`, spike **P0.1**). It is a
spike: `publish = false`, no git remotes, nothing released.

**What this crate decides.** Given a ternary weight vector `w` and a Q32.32
input vector `x`, it computes `sum_i w_i * x_i` **exactly** -- checked
arithmetic, typed overflow, no silent wrap -- and it produces the *same bits*
the published crate produces, so the two kernels can be swapped without
changing a single downstream byte. It also states, in type rather than in a
comment, that a lane cannot be both `+1` and `-1`.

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
holds because the type cannot be built any other way. There is no `assert!`
standing in for the rule at a use site, and a use site cannot violate it.

### The signed-popcount identity

For a 0/1 selector mask `x` over the same 64 lanes:

```text
sum_i w_i * x_i  =  popcount(pos & x) - popcount(neg & x)
                 =  2 * popcount(pos & x) - popcount((pos | neg) & x)
```

The sum only sees lanes where `x` is set, and on such a lane the trit is
`+1`, `-1` or `0` -- so the two popcounts are exactly the counts of the
first two cases. The second form is the same shape as the z3-sm89 ternary GEMM
identity (`a . w = 2 * agree - nz`). A 64-lane integer dot product costs four
instructions and one popcount, with no per-lane branch:
`swar::masked_dot`.

## Exactness policy

- The **accumulator path** (`swar::matvec_exact`, `swar::project_exact`) is
  checked and exact: the sum is carried in a signed 64-bit integer of Q32.32
  fractional units, every step is a checked add/subtract, and a total outside
  the i64 range returns the typed `AccumError::Overflow` instead of wrapping.
- The **Q32 scalar ops** (`q32::Q32::add_frac`, `sub_frac`, `mul`) mirror
  the published crate's *wrapping* semantics bit for bit. They exist so the
  parity harness can compare like with like; the library's own accumulate path
  never calls them.

The published crate's `add_frac(f)` / `sub_frac(f)` are exactly the 64-bit
`wrapping_add` / `wrapping_sub` of the zero-extended addend. This crate
**verifies** that by brute force rather than assuming it
(`tests/props.rs::accumulator_is_mod_2_64`, 208,090 checks), which is what
makes the published `matvec` equal to `(sum_pos x - sum_neg x) mod 2^64` and
therefore independent of the order the terms are accumulated in.

### Which order-independence formulation is certified

> **Certified [proved by brute force, 2026-12-30]:** the published crate's
> `matvec` output is a function of the **multiset** of `(trit, input)` terms
> only. Permuting the terms -- permuting the words, permuting the lanes inside
> the words, or both -- leaves the output bit-identical. Verified in 600 cases
> x 8 permutations, across six widths (16..512 trits) and five seeds.
>
> The same property is verified for this crate's checked accumulator.
>
> **Certified at the accumulator level, including the wrapping regime:** the
> published accumulator's order-independence is brute-forced over values that
> **cross `2^64`** (2,000 seeds x 4 permutations, negative start, large terms).
> A *matvec* over `u32` inputs cannot reach that regime -- it would need
> `>= 2^31` lanes, i.e. 8 GiB of inputs -- so the wrap regime is certified
> where it is reachable, and the matvec-level parity is certified in the
> no-wrap regime. This boundary is stated rather than blurred.

Exactness needs the order lemma **only because** this crate's i64 accumulation
forbids wraps. Because the order of the additions cannot change the total
`S` (integer addition is commutative and associative -- verified, not
assumed), it cannot change the overflow *decision* either. So the two paths
agree exactly whenever `|S| < 2^63`, and the single point of divergence is
`|S| > i64::MAX`, where this crate returns `AccumError::Overflow` and the
published crate returns a wrapped value.

## Reserved code 11

| path | code 11 |
|---|---|
| published `matvec` | contributes 0 |
| published `mag_word` | counts as **non-zero** |
| `encode::decode` (strict) | typed error `DecodeError::ReservedCode` |
| `encode::decode_lenient` | read as the zero trit (matches `matvec`) |

Two disjoint masks have three states, so no dual bitplane can carry both
published semantics at once. The crate pins the difference with an explicit
identity instead of a shrug:

```text
published_mag(word) == plane_nonzero_count + reserved_count
```

which is asserted over 10,000 random words in the parity harness and over
20,000 more in the property suite.

## What is inside (v0.1.0)

- `plane` -- `BitPlane` (64 lanes, disjoint masks) and `TernaryVec`
  (a vector of blocks with a declared number of meaningful lanes).
- `encode` -- SWAR conversion between the published 2-bit packed words and the
  bitplanes: the two halves of the codes are separated with four masks and
  gathered by a five-step bit compaction, so a 16-trit word becomes a 16-bit
  `pos` mask and a 16-bit `neg` mask with no per-trit loop. `decode`,
  `decode_lenient`, `decode_into` (no allocation), `encode` (round trip).
- `swar` -- `masked_dot` (the signed-popcount kernel), `matvec_exact` (the
  skip-zero kernel), `matvec_exact_lane` (the branchless control kernel),
  `matvec_alpha_exact`, and `project_exact` (the two chirp projections plus
  the non-zero count).
- `q32` -- a two-limb Q32.32 mirror of the published crate's semantics, for
  the parity harness and for the alpha scale.

## Parity verdict

**Green.** Bit-identical to the published `ternary-engine-q32` 0.1.0 on:

- all three shipped goldens (`delta_slot_48_ternary`, `matvec_ternary`,
  `mlp` -- the third is a dense Q8.24 path with no ternary data, so it is
  recorded as not-applicable rather than claimed);
- the 17 of the published suite's 31 tests whose data enters the ternary
  kernel (the other 14 -- Q8.24 dense path, GRU, activations, FNV receipt --
  never reach the ternary kernel; the published crate's own 31/31 suite is the
  authority for those, and the crate's names are pinned in the harness);
- **100,000 seeded random pairs** (seed `0xB175EED001234567`), each compared
  on the matvec, the alpha-scaled matvec, the projection and the magnitude.

The gate has teeth: a one-character mutation of the lane mapping in the
decoder was caught by 5 of the 6 parity tests on the next run.

## House gates

```text
#![forbid(unsafe_code)]                      in src/lib.rs; grep unsafe: none
#![no_std] + extern crate alloc              yes
zero third-party runtime dependencies         cargo tree: dev-dependencies only
ternary-engine-q32 = "0.1.0" (dev only)      registry pin, sha256 81ace589...
edition 2021, rust-version 1.70              verified with cargo +1.70.0 test
cargo clippy --all-targets -- -D warnings    clean
cargo fmt --check                            clean
cargo test / --release / +1.70.0             16 tests, 0 failed
publish = false                              set
```

The published crate is a **dev-dependency only**: it is the parity oracle and
is never linked into the library. It is consumed **by version from crates.io**,
never by path.

## Certified / measured / [design]

- **Certified** (in-crate, reproducible): the bit-identical parity above; the
  `mod 2^64` accumulator lemma; the order-independence property in both the
  no-wrap and the wrapping regime; the signed-popcount identity; the typed
  disjointness invariant; the reserved-code semantics.
- **Measured** (this machine, this run -- see `RESULTS.md`): matvec
  throughput against the published scalar path at 32/64/256/1024 trits, and the
  bytes-per-vector comparison.
- **[design]** (not built here): the GPU legs. The dual-bitplane proposal in
  the source maps onto the warp `__ballot`/`popc` path (z3-sm89's b1 ternary
  GEMM), but this crate is the CPU/no_std portable lane only. The byte-sliced
  INT8 Tensor Core projection is explicitly *not* the throughput path -- the
  estate measured b1 = 8x int8 on sm_89 -- and nothing measured here transfers
  to the GPU without a separate measurement.

## Reproducing

```bash
cargo test                       # 16 tests
cargo +1.70.0 test               # MSRV
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo run --release --example bench_matvec
```

The published crate is fetched from crates.io. To re-run its own suite:

```bash
curl -sL https://static.crates.io/crates/ternary-engine-q32/ternary-engine-q32-0.1.0.crate \
  | tar xz -C <scratch>/
cd <scratch>/ternary-engine-q32-0.1.0 && cargo test --release   # 31 passed
```

## Licence

MIT OR Apache-2.0, matching the estate's house choice.
