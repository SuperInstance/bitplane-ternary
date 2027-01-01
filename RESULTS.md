# RESULTS — bitplane-ternary

## Publication status (2027-01-01)

`bitplane-ternary` 0.1.0 is live on crates.io [verified-by-fetch,
2027-01-01T01:40:08Z]: checksum
`49d19853aceeb161f96b7abd15009ee7ff408e8e0ca6f03df8f79c7b9aa495e7`,
published 2027-01-01T00:10:41Z, not yanked. crates.io lists one version,
0.1.0. The 0.1.1 probe returned 404. This tree is the 0.1.1 candidate.
This lane does not publish it.

The spike sentences below that say `publish = false` are the 2026-12-30
record. They are publication-stale. The
honest negatives from that spike stay: branchless control 0.54-0.57x,
the density claim correction, and one-shot decode+matvec 0.62-1.08x.
Those figures were not re-measured in this pass.

The 0.1.1 re-gate is section 9.

---

# RESULTS — bitplane-ternary v0.1.0 (spike P0.1)

Date: 2026-12-30 AKST. Lane: algebraic-AI program, spike **P0.1**
(`.research-cache/algebraic-ai/PROGRAM-QWEN.md` section 5). Scope lived
entirely under `breakthroughs/rnd/bitplane-ternary/`. At that date the
spike manifest said `publish = false` and the crate had no git remotes.
That publication sentence is the spike record, not the current crates.io
status. No `/tmp` usage (the published crate was unpacked under
`/home/proart/pub49/`, outside the deliverable).

Machine: AMD Ryzen AI 9 HX 370 (24 threads), WSL2, `rustc 1.99.1`, MSRV
toolchain `1.70.0`. Reference crate: `ternary-engine-q32` 0.1.0 from
crates.io, sha256 `81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac`
(matches the registry checksum).

Evidence labels follow `docs/VERIFY.md`: `[proved]` / `[measured]` /
`[design]` / `[inferred]`.

---

## 1. Asked vs measured

| # | Asked | Measured | Status |
|---|---|---|---|
| 1 | Library: dual-bitplane representation of the SAME ternary vectors (`pos`:u64, `neg`:u64), disjointness invariant **typed, not asserted** | `BitPlane` with private masks; the only constructors (`new`, `try_new`, `from_weights`) refuse overlap, the only mutator (`set_lane`) clears both bits first. No `assert!` at any use site; the type cannot be built overlapping. 64,000 random mutations verified | done |
| 2 | Branchless SWAR ternary matvec accumulate (signed popcount trick `pos&x` vs `neg&x`; document the identity) | `swar::masked_dot` = `popcount(pos&x) - popcount(neg&x)` (and the `2*popcount(pos&x) - nz` form), whole 64-lane dot in 4 instructions, no per-lane branch; identity verified against a naive sum in 20,000 random cases | done |
| 3 | Q32.32 integer accumulate **EXACT** (checked i64; no wrap silently; overflow typed) | `swar::matvec_exact` / `project_exact` carry the sum in a checked i64 of Q32.32 fractional units; overflow returns `AccumError::Overflow{terms}` and leaves the total untouched. The typed path is unit-tested directly | done |
| 4 | **THE GATE**: parity vs the published crate's goldens; decode bitplane vectors -> run both paths -> bit-identical on all 31 tests' data + 10^5 seeded random pairs; any mismatch = stop | 3/3 shipped goldens bit-identical; 17/17 published tests whose data reaches the ternary kernel bit-identical (the other 14 never reach it -- dense Q8.24 / GRU / activations / FNV); 100,000 seeded random pairs bit-identical on matvec, alpha-matvec, projection and magnitude. **No mismatch. Kill not fired** | done |
| 5 | Order-independence lemma **verified, not assumed**: brute property, permute the multiply-accumulate order across seeds/widths, assert identical results; state which formulation is certified | 600 cases x 8 permutations (word-level and lane-level permutations, 6 widths 16..512 trits, 5 seeds): published output and this crate's output both unchanged. The `mod 2^64` accumulator lemma verified by 208,090 checks, including 8,000 permutations **in the wrapping regime**. Certified formulation stated in README section "Which order-independence formulation is certified" | done |
| 6 | Bench: matvec throughput bitplane vs the scalar q32 path at widths 32/64/256/1024, same data, cycles or ns via `std::time` over N iters, min-of-5; report RATIOs | see section 4. Skip-zero SWAR kernel: **1.59x / 2.09x / 1.96x / 2.09x** (published_ns / bitplane_ns). One-shot (decode+matvec): 0.62x / 0.81x / 1.01x / 1.08x. Branchless per-lane control: 0.54-0.57x (a negative) | done |
| 7 | Memory-bytes-per-vector comparison (the geometric-space saving evidence line) | see section 5. **Both** encodings are 2 bits/trit: the published packed words and this dual bitplane are byte-for-byte the same density (0.25 B/trit). The saving is against **dense** vectors: 16x vs f32 / Q32.32 (4 B/trit); floor log2(3) = 1.585 bits/trit | done, with a corrected claim |
| 8 | House gates: forbid unsafe, zero third-party deps (`ternary-engine-q32` allowed as dev-dep, documented), clippy -D warnings, fmt, cargo +1.70.0 test, README house voice (bitplane encoding, certified vs measured vs [design] for GPU legs), RESULTS asked-vs-measured | all green, section 3. `ternary-engine-q32 = "0.1.0"` is a **dev-dependency only**, consumed by version from crates.io (never a path), documented in Cargo.toml and README | done |
| 9 | GPU legs | **not built.** `[design]`: the source's dual-bitplane proposal maps onto the warp `__ballot`/`popc` path (z3-sm89 b1 ternary GEMM); the byte-sliced INT8 Tensor Core projection is explicitly not the throughput path (estate measured b1 = 8x int8 on sm_89). Nothing here transfers to the GPU without a separate measurement | deliberately out of scope |

---

## 2. File tree

```text
breakthroughs/rnd/bitplane-ternary/
  Cargo.toml            zero runtime deps; dev-dep ternary-engine-q32 = "0.1.0"; publish = false at spike time (0.1.0 is now live; see publication status); edition 2021; rust-version 1.70
  Cargo.lock            pins ternary-engine-q32 0.1.0 (registry checksum 81ace589...)
  .gitignore            /target
  README.md             house voice: encoding, invariant, identity, exactness policy, certified/measured/[design]
  RESULTS.md            this file
  seeds.json            every randomized seed, recorded before the first measurement run
  src/lib.rs            #![no_std] #![forbid(unsafe_code)]; module map and the exactness policy
  src/plane.rs          BitPlane (64 lanes, typed disjointness), TernaryVec
  src/encode.rs         SWAR packed <-> bitplane conversion, strict / lenient / decode_into, round trip
  src/q32.rs            two-limb Q32.32 mirror of the published crate's semantics (wrapping, as published)
  src/swar.rs           masked_dot, matvec_exact, matvec_exact_lane, matvec_alpha_exact, project_exact, checked accumulator
  tests/common/mod.rs   xorshift64 generator (same generator as the published crate's test Rng)
  tests/parity.rs       THE GATE: goldens, the 31-test coverage map, 100k differential, reserved-code semantics
  tests/props.rs        order independence, mod-2^64 lemma, signed-popcount identity, disjointness, round trip
  examples/bench_matvec.rs   the throughput bench (std::time, min-of-5)
  goldens/              the published crate's three golden files, copied verbatim (sha256 in RESULTS)
  logs/                 clippy.log fmt-check.log test-debug.log test-release.log test-msrv-1.70.log
                        properties.log bench.log bench_run{1,2,3}.log deps.log published-crate-suite.log
```

---

## 3. Gate outputs (2026-12-30)

```text
cargo clippy --all-targets -- -D warnings  -> clean            (logs/clippy.log)
cargo fmt --check                          -> clean            (logs/fmt-check.log)
cargo test                                 -> 16 passed, 0 failed
cargo test --release                       -> 16 passed, 0 failed
cargo +1.70.0 test                         -> 16 passed, 0 failed   (MSRV)
#![forbid(unsafe_code)]                   -> in src/lib.rs; grep unsafe: none
#![no_std] + extern crate alloc            -> yes
cargo tree                                 -> bitplane-ternary v0.1.0
                                              [dev-dependencies]
                                              +- ternary-engine-q32 v0.1.0     (zero runtime deps)
publish = false                            -> set at spike time; 0.1.0 is now live on crates.io
published crate's own suite (crates.io tarball, sha256 81ace589...)
                                             -> 31 passed, 0 failed  (logs/published-crate-suite.log)
```

Test breakdown: 4 unit (lib) + 6 parity + 6 property = 16.

---

## 4. Parity verdict

### 4.1 Shipped goldens

| golden | what is compared | verdict |
|---|---|---|
| `delta_slot_48_ternary` | our `project_exact` -> the published 48-byte DELTA_SLOT layout -> bytes + FNV-1a128 receipt | **bit-identical** (`0b00000003de...0001`, digest `da03cefe48c8a8ec22b27d60cccdee1a`) |
| `matvec_ternary` | our `matvec_alpha_exact` on the 4 published rows -> 32 bytes vs the published file | **bit-identical** (`9376a42a03...`, digest `cdc291b3a86300f4e54f08a1ed866bcf`) |
| `mlp` | dense Q8.24 forward pass -- **no ternary data** | not applicable, recorded as such (not claimed) |

### 4.2 The published suite's 31 tests

31 names pinned in `tests/parity.rs`. 17 carry data that enters the ternary
kernel and are compared bit for bit through both paths; 14 never reach the
ternary kernel and the published crate's own 31/31 suite is the authority for
them.

| published test | verdict |
|---|---|
| tile_word_is_deterministic_and_never_emits_reserved_code | bit-identical (lane weights vs `code_to_weight`, plus packed round trip) |
| code_to_weight_is_canonical | bit-identical (lane weight vs `code_to_weight` for codes 0..3) |
| mag_word_counts_nonzero_trits | bit-identical **up to the reserved-count identity** (`published_mag == plane_nonzero + reserved_count`, 10,000 words) |
| project_matches_u64_oracle_across_tiles_and_steps | bit-identical (dot, dot2, mag; 4 word-counts x 4 steps) |
| matvec_matches_i64_oracle | bit-identical (4 word-counts) |
| matvec_is_deterministic_and_alpha_scales | bit-identical (base and alpha-scaled) |
| golden_slot_matches_de03_byte_for_byte | bit-identical (dot, dot2, mag, 48 bytes) |
| golden_slot_field_layout_is_canonical | payload bit-identical (data_a, data_b); the layout itself is the published crate's |
| fnv1a128_receipt_matches_de03 | the receipt over OUR slot bytes is the published digest |
| de03_slot_file_matches_recompute | bit-identical (published golden file vs our recomputation) |
| matvec_file_matches_recompute_and_digest | bit-identical (published golden file vs our recomputation) |
| add_sub_frac_match_u64_oracle | bit-identical (Q32 limb semantics, 8 edges x 5 addends + 100,000 random) |
| mul_matches_i128_oracle | bit-identical (10 edges^2 + 50,000 random) |
| mul_frac_matches_oracle | bit-identical (50,000 random) |
| wrapping_add_sub_neg_are_limb_two_complement | bit-identical (50,000 random + the 1000-step add_frac accumulation) |
| ordering_and_sign | bit-identical (comparison and sign) |
| constants_have_documented_values | bit-identical (bit patterns) |
| the other 14 (mlp golden, GRU x2, Q8.24 linear x2, requant x2, relu, sigmoid x2, tanh, gen_q8, FNV x2) | **no ternary data** -- published suite is the authority (31/31 green) |

### 4.3 Differential and properties

| property | cases | verdict |
|---|---|---|
| seeded random pairs (seed `0xB175EED001234567`): matvec + alpha-matvec + projection + magnitude, widths 16..256 trits, 7 density regimes incl. all-zero / all-plus / all-minus / sparse, plus length-mismatch cases | **100,000** | all bit-identical |
| order independence (seed `0x011DE7EE5EED0001`): permute pairs and lanes, 6 widths, 5 seeds | 600 cases x 8 permutations = **4,800** | identical every time, both paths |
| `mod 2^64` accumulator lemma (seed `0xACC0000000000001`): `add_frac`/`sub_frac` vs the u64 wrapping oracle, plus permutations **across the 2^64 boundary** | **208,090** | all agree |
| signed-popcount identity vs a naive per-lane sum | 20,000 | agrees |
| reserved-code paths (strict refuses, lenient matches the published matvec) | 20,000 | agrees |
| packed -> bitplane -> packed round trip | 20,000 | identity |
| disjointness invariant under 32 random lane mutations x 2,000 vectors | 64,000 | never broken |

**Property count: 436,890 randomized checks** (100,000 + 4,800 + 208,090 +
64,000 + 20,000 + 20,000 + 20,000), plus 17 published-test mirrors and 3
goldens.

**Gate teeth:** a one-character mutation of the lane mapping in the decoder
(`i % 64` -> `(i + 1) % 64`) was caught by 5 of the 6 parity tests on the
next run; the mutation was reverted and the suite re-verified green.

---

## 5. Throughput and memory

Method: `std::time::Instant`, single thread, release build (`opt-level = 3`,
`lto = true` -- note this profile also applies to the published crate when it
is built as a dependency, so the baseline is **not** handicapped; the crate's
own published profile is `opt-level = "s"`). Each number is the **minimum of
5 reps**, each rep scaled by a calibration step to at least 120 ms. Same words,
same inputs for every path. The bitplane rows are measured on already-decoded
planes; the decode cost is reported separately, because a fair end-to-end
number has to include it.

Four runs were taken (`logs/bench_run{1,2,3}.log`, `logs/bench.log`); the
table below is the median run, and the spread is stated.

### 5.1 Throughput (ns per matvec; ratio = published_ns / bitplane_ns, > 1 means the bitplane is faster)

| trits | published (scalar Q32) | bitplane (skip-zero SWAR) | ratio | bitplane (branchless lane, control) | ratio | decode | one-shot (decode+matvec) | ratio |
|---|---|---|---|---|---|---|---|---|
| 32 | 14.5 ns | 9.1 ns | **1.59x** | 25.7 ns | 0.57x | 11.7 ns | 23.3 ns | 0.62x |
| 64 | 28.2 ns | 13.5 ns | **2.09x** | 51.8 ns | 0.54x | 18.2 ns | 34.8 ns | 0.81x |
| 256 | 114.6 ns | 58.4 ns | **1.96x** | 206.6 ns | 0.56x | 59.4 ns | 113.3 ns | 1.01x |
| 1024 | 458.0 ns | 219.1 ns | **2.09x** | 814.1 ns | 0.56x | 209.7 ns | 423.1 ns | 1.08x |

Run-to-run spread over the four runs: the ratios moved by <= 3% on the
published-vs-bitplane columns (e.g. 2.09x at 1024 trits ranged 2.085-2.122x);
one run showed a system-noise outlier on the published baseline at 256 trits
(202 ns instead of ~115 ns, which inflated that run's ratio to 3.61x). The
numbers above are the median run; the raw logs are in `logs/`.

### 5.2 Memory bytes per vector

| representation | bytes | bits/trit | vs published |
|---|---|---|---|
| published packed words (2-bit codes, 16 trits / u32) | 4 B / 16 trits | 2.000 | -- |
| **dual bitplane (pos + neg u64, 64 lanes / 16 B)** | 16 B / 64 trits | 2.000 | **1.00x (identical)** |
| dense f32 activations | 4 B / trit | 32.000 | 16.0x smaller |
| dense Q32.32 activations | 4 B / trit | 32.000 | 16.0x smaller |
| int8 activations | 1 B / trit | 8.000 | 4.0x smaller |
| information-theoretic floor for a trit | -- | log2(3) = 1.585 | 1.26x smaller than both encodings |

**The geometric-space saving line, stated honestly:** the dual bitplane is
**not** smaller than the published crate's 2-bit packing -- the two are the
same density (0.25 B/trit). The 16x saving is against **dense** f32 / Q32.32
activations, and it is real, but it is a saving the published crate already
also enjoys. What the bitplane buys over the published crate is the *access
pattern* (popcount/SWAR, skip-zero), not the byte count. Any claim of "16x
memory saving versus the published crate" would be false, and is not made.

---

## 6. Findings (8)

1. **The parity gate is green.** The dual-bitplane path is bit-identical to
   `ternary-engine-q32` 0.1.0 on all three shipped goldens, on the 17
   published tests whose data reaches the ternary kernel, and on 100,000
   seeded random pairs across matvec, alpha-matvec, projection and magnitude.
   The pre-registered kill ("ANY parity mismatch -> kill the SWAR-matvec
   parity claim") did **not** fire. The claim survives: the SWAR bitplane
   computes the same trit matvec as the published crate.

2. **The `mod 2^64` lemma is verified, not assumed -- but its reach is
   narrower than the note implies.** `add_frac`/`sub_frac` are exactly the
   64-bit wrapping add/sub of the zero-extended addend (208,090 brute checks),
   so the published `matvec` is `(sum_pos x - sum_neg x) mod 2^64`. **But a
   matvec over u32 inputs can never reach the wrap**: `|S| <= K * (2^32 - 1)`
   needs `K >= 2^31` lanes, i.e. 8 GiB of inputs. The wrap regime is
   therefore certified only at the accumulator level -- where it IS reachable,
   and was brute-forced across the 2^64 boundary (8,000 permutations). The
   matvec-level parity is certified in the no-wrap regime. The certified
   formulation is stated in the README; the honest version is narrower than
   "the accumulator is order-independent, therefore the matvec is".

3. **Exactness needs the order lemma ONLY because this crate's i64
   accumulation forbids wraps.** The order of the additions cannot change the
   total `S` (integer addition is commutative and associative -- verified by
   the brute permutation property, not assumed), so it cannot change the
   overflow *decision* either. The two paths therefore agree exactly whenever
   `|S| < 2^63`, and the single point of divergence is `|S| > i64::MAX`,
   where this crate returns `AccumError::Overflow` and the published crate
   returns a wrapped value. Without the order lemma we could not make that
   statement at all: a wrapping implementation could in principle land on a
   different value depending on the order it was summed in.

4. **The reserved code 11 is not a trit, and no dual bitplane can carry both
   published semantics.** The published `matvec` treats code 11 as weight 0;
   its `mag_word` counts it as non-zero. Two disjoint masks have exactly
   three states, so the crate offers a strict decoder that refuses code 11
   with a typed error and a lenient decoder that reads it as the zero trit
   (matching `matvec` exactly), and pins the difference with the identity
   `published_mag == plane_nonzero + reserved_count` rather than a shrug.
   The published generator never emits code 11, so this is an edge, not a
   default path -- but it is a real semantic seam and it is now written down.

5. **Steady state is 1.6-2.1x the published scalar path; one-shot is parity
   or slower.** The skip-zero kernel wins at every width (1.59x at 32 trits,
   2.09x at 1024). But the decode has to be amortised: one-shot
   (decode + matvec) is 0.62x at 32 trits and only breaks even around 256
   trits. The realistic inference regime -- weights decoded once into a
   resident buffer, then used for every input -- is the steady-state column;
   a one-shot per-call comparison is the honest worst case and is reported
   too.

6. **The branchless per-lane kernel is a negative result, and it is
   informative.** A branchless `w * x` per lane (no data-dependent branch at
   all) runs at 0.54-0.57x of the published path -- slower than the
   published code, which *has* two data-dependent branches per trit. So the
   published scalar loop is not slow because of branches: the win of the
   skip-zero kernel comes from **touching only the non-zero lanes** (half the
   lanes on a uniform splitmix tile), not from removing mispredictions. The
   hypothesis that the published loop is branch-bound is `[inferred]` and was
   not measured (no perf counters on this box).

7. **The memory line is a correction, not a win.** The dual bitplane and the
   published 2-bit packing are the **same density** (2 bits/trit, 0.25 B/trit):
   the dual-bitplane is not a space optimisation relative to the published
   crate. The 16x saving is against dense f32 / Q32.32 activations (4 B/trit),
   which the published crate enjoys equally. Both encodings sit 26% above the
   information-theoretic floor for a trit (log2(3) = 1.585 bits); a
   3-states-per-trit packing at 1.585 bits is `[design]` and is not built
   here. If the program's geometric-space saving argument needs a denser
   weight encoding, the bitplane is the wrong lever -- this measurement says
   so.

8. **The GPU legs remain `[design]` and are not covered by these numbers.**
   The source's dual-bitplane proposal maps onto the warp `__ballot`/`popc`
   path (z3-sm89's b1 ternary GEMM, already measured there), and the
   byte-sliced INT8 Tensor Core projection is explicitly not the throughput
   path (b1 = 8x int8 measured on sm_89). This crate is the CPU/no_std
   portable lane only; nothing measured here (a 24-thread desktop CPU under
   WSL2) transfers to an sm_89 kernel without a separate measurement. The
   lane that *does* carry over is the *encoding*: two disjoint masks map
   directly onto `__ballot`-style warp primitives, and the signed-popcount
   identity is the same shape as the b1 identity the estate already proved.

---

## 7. Kill verdict

The program pre-registered: "ANY parity mismatch on goldens or differential
=> kill the SWAR-matvec parity claim; do not 'fix' by relaxing semantics. If
parity holds but no workload beats scalar, publish the negative and narrow
SWAR to state-update/parity-count primitives."

**Parity holds** (finding 1), so the first kill did not fire. The second
branch is only half applicable: the skip-zero kernel *does* beat the scalar
path (1.6-2.1x) in the steady state, but the branchless per-lane kernel does
not (0.54-0.57x) and the one-shot path does not (0.62-1.08x). The honest
narrowing is therefore: **SWAR is worth it for the skip-zero accumulate over
resident bitplanes, and for the popcount primitives (`masked_dot`,
`masked_nonzero`, non-zero counting) -- not as a general branchless matvec.**

No semantics were relaxed anywhere to make this green. The one place the two
implementations deliberately differ is documented in finding 3 (typed overflow
instead of a wrapped value), and that difference is unreachable in the
published crate's own operating range.

---

## 8. Raw artifacts

```text
logs/clippy.log              clippy --all-targets -- -D warnings (clean)
logs/fmt-check.log           cargo fmt --check (clean)
logs/test-debug.log          cargo test
logs/test-release.log        cargo test --release
logs/test-msrv-1.70.log      cargo +1.70.0 test
logs/properties.log          cargo test --release -- --nocapture (the case counts)
logs/bench.log               the benchmark table in section 5.1
logs/bench_run{1,2,3}.log    the three repeat runs behind the spread statement
logs/deps.log                cargo tree (zero runtime deps)
logs/published-crate-suite.log   the published crate's own 31/31 run
goldens/                     the published crate's golden files, copied verbatim
```

Golden file digests (copied from the published crate):

```text
71cca9d35b1911be8c8021d6921bc6934b765f8332729f468575261a3a0d2c31  goldens/delta_slot_48_ternary.bin
204a0e63ed8d90b11fd1868ba6eb345a213504d55263f93781b1b54b88e44b79  goldens/delta_slot_48_ternary.hex
b4a97d67cf12697a8d196b5a041d480716520e66dfd81f83c1e69a000af89f01  goldens/matvec_ternary.bin
6eb67059e2def833d7a463db21cb4b30b51513236b2f3431fcae8a2714c68eef  goldens/matvec_ternary.hex
3fcd789136b0918cd8bc26ce3e11a1e0db96e07affde2c560a3331f6bf9fa870  goldens/mlp.bin
0eef948433ce6483451557ad90c8052a302bc3e228c1e393bd5a0875320e53c3  goldens/mlp.hex
```

---

## 9. 0.1.1 parity re-gate (2027-01-01)

Date: 2027-01-01. Pre-registration frozen at 2027-01-01T01:36:57Z,
sha256 `b3f7a55ecc07c74f73db5b99987001c100c08939f2ba88ab08bc5336d77a73a3`,
before the first `cargo test` of this candidate. Kill text was not
retuned.

Live oracle: `ternary-engine-q32` 0.2.0, checksum
`fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`.
Regression oracle: `ternary-engine-q32` 0.1.0, checksum
`81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac`.
Both are dev-dependencies. `cargo tree --locked` shows zero runtime
dependencies.

Before the run, the fetched 0.2.0 files `src/ternary.rs`, `src/q32.rs`,
`src/delta_slot.rs`, `src/hash.rs`, and the three golden files were
byte-identical to 0.1.0 [measured by file compare]. `src/lib.rs` differed
only by the additive wire, ring, and pull modules. The run below is the
authority for kernel-reaching bytes.

### 9.1 Gate outputs

```text
cargo fmt --check                          -> clean
cargo +1.101.0 clippy --all-targets -- -D warnings -> clean
cargo test --locked                        -> 20 passed, 0 failed
                                              (4 lib + 6 parity + 3 parity_010
                                               + 6 props + 1 README doctest)
cargo +1.70.0 test --locked                -> 20 passed, 0 failed
#![forbid(unsafe_code)]                   -> in src/lib.rs
#![no_std] + extern crate alloc            -> yes
cargo tree --locked                        -> bitplane-ternary v0.1.1
                                              [dev-dependencies]
                                              +- ternary-engine-q32 v0.1.0
                                              +- ternary-engine-q32 v0.2.0
0.1.0 on crates.io                         -> live
0.1.1                                      -> candidate; this lane does not publish
```

`cargo +1.70.0` read the version-3 lockfile with `--locked`. The lockfile
was not moved aside. The repository ignores `**/Cargo.lock`, so the lock
stays local. It pins `ternary-engine-q32` 0.1.0 checksum
`81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac` and
0.2.0 checksum
`fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753`.

### 9.2 Kill results

| ID | Printed | Verdict |
|---|---|---|
| K1 | `0.2.0: 100000/100000`; kernel-reaching published tests `17/17`; published names accounted `35/35`; goldens bit-identical | held |
| K2 | `0.1.0: 100000/100000`; delta-slot and matvec goldens bit-identical | held |

ANY parity mismatch would have stopped the release. No mismatch was
observed. 0.2.0's additive wire, ring, and pull surface did not change a
kernel-reaching byte in this gate. The `mlp` golden remains dense Q8.24
and not-applicable.

The four additive 0.2.0 tests (`dropped_carry_term_changes_the_digest`,
`limb_algorithm_matches_u128_definition_on_pinned_inputs`,
`mutated_prime_changes_the_digest`,
`seeded_sweep_matches_independent_definition`) are FNV negative controls.
They do not enter the ternary kernel. The kernel-reaching set stayed the
same 17 names.

### 9.3 What this pass did not re-measure

The 2026-12-30 throughput table in section 5 stays the measurement of
record [measured, prior run]. This pass did not re-time the kernels.
The honest negatives stay in the same font: branchless control
0.54-0.57x, density identical to the published packing at 2 bits/trit,
one-shot decode+matvec 0.62-1.08x. GPU legs stay `[design]`.

Golden digests were re-hashed on 2027-01-01 and match section 8.

The recorded gate output is `logs/regate-0.1.1.log`.

### 9.4 Blast radius

crates.io reverse dependencies of `bitplane-ternary`, fetched
2027-01-01T01:40:08Z: **0/0**. No published crate depends on it.

crates.io reverse dependencies of the oracle `ternary-engine-q32`:
**2/2**, both `kind = dev`, requirement `^0.1.0`:
`delta-slot-cross-hw` 0.1.0 and `bitplane-ternary` 0.1.0.

Re-gate against the 0.1.1 candidate:

- Scratch consumer requiring `bitplane-ternary = "0.1.1"`, patched with
  `[patch.crates-io]` to this tree: ran, `cargo tree` resolved the path
  candidate. **1/1**.
- Scratch consumer requiring `bitplane-ternary = "0.1.0"`, same patch:
  resolved `bitplane-ternary` 0.1.1 from the path and ran. **1/1**.
- `delta-slot-cross-hw` does not depend on `bitplane-ternary`, so a
  bitplane patch does not enter it. Its CPU suite, still on oracle
  0.1.0, passed **15/15** (11 parity + 4 property). The CUDA
  `gpu_harness` identity run was not repeated in this pass.

The published `ternary-engine-q32` 0.2.0 crate's own suite passed
**35/35** integration tests, plus **25/25** library unit tests. That
suite is the authority for the 18 published names that never enter the
ternary kernel.

