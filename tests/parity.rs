//! THE GATE: bit-identical parity between the dual-bitplane path and the
//! published `ternary-engine-q32` 0.2.0 (crates.io, sha256
//! fbc5bcf4bdbf5a2fc52beae1a9d42c789215bb68d583ed9fb0f55dd5f13f8753).
//! The 0.1.0 oracle is the regression fixture in `tests/parity_010.rs`.
//!
//! The published crate is a **dev-dependency only**: it is the oracle, never
//! linked into the library. Every comparison below runs the *same data* through
//! both paths and requires the two results to agree bit for bit.
//!
//! Coverage of the published suite is tracked per test name in
//! `published_31_test_data_coverage`: 31 names, each either
//! `BitIdentical` (the data enters a kernel this crate reimplements and both
//! paths are compared) or `NotTernary` (the data never enters the ternary
//! kernel -- the dense Q8.24 path, the GRU cell, the activation functions or
//! the FNV receipt -- so the published crate's own suite is the authority; see
//! RESULTS.md).

mod common;

use std::fs;
use std::path::PathBuf;

use bitplane_ternary::encode::{decode, decode_lenient, encode, trit_code, DecodeError};
use bitplane_ternary::plane::TernaryVec;
use bitplane_ternary::q32::Q32;
use bitplane_ternary::swar::{matvec_alpha_exact, matvec_exact, project_exact};

use common::{random_valid_word, Rng};

use ternary_engine::delta_slot::{DeltaSlot, DELTA_SLOT_LEN};
use ternary_engine::hash::{fnv1a128, splitmix32};
use ternary_engine::q32::Q32 as CrateQ32;
use ternary_engine::ternary::{
    code_to_weight, mag_word, matvec as crate_matvec, matvec_alpha as crate_matvec_alpha,
    project as crate_project, tile_word, TRITS_PER_WORD,
};

/// Root of the copied golden files (the published crate's own golden bytes).
fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read_golden(name: &str) -> (String, Vec<u8>) {
    let hex = fs::read_to_string(manifest().join("goldens").join(format!("{name}.hex"))).unwrap();
    let bin = fs::read(manifest().join("goldens").join(format!("{name}.bin"))).unwrap();
    (hex.trim().to_string(), bin)
}

fn hex_encode(b: &[u8]) -> String {
    let mut s = String::new();
    for &x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

/// Words for one row, exactly as the published crate's goldens build them.
fn golden_words(nwords: usize, seed: u32) -> Vec<u32> {
    (0..nwords)
        .map(|w| tile_word((w as u32) * TRITS_PER_WORD, seed))
        .collect()
}

/// Golden xs: `splitmix32(0xE000 + i)`.
fn golden_xs(n: usize) -> Vec<u32> {
    (0..n).map(|i| splitmix32(0xE000 + i as u32)).collect()
}

/// Our bitplane view of the published crate's packed words.
fn planes_of(words: &[u32]) -> TernaryVec {
    let trits = words.len() * TRITS_PER_WORD as usize;
    decode(words, trits).expect("published tile words never carry the reserved code")
}

/// Compare the two matvec paths on the same data. Panics with a counterexample
/// on the first disagreement.
fn assert_matvec_identical(words: &[u32], xs: &[u32], label: &str) {
    let v = planes_of(words);
    let ours = matvec_exact(v.planes(), v.trits(), xs).expect("no overflow in this regime");
    let theirs = crate_matvec(words, xs);
    assert_eq!(
        ours as u64,
        theirs.to_bits(),
        "matvec mismatch [{label}]: ours={ours:#018x} crate={:#018x}",
        theirs.to_bits()
    );
}

/// Compare the two projection paths on the same data.
fn assert_project_identical(words: &[u32], t: u32, label: &str) {
    let v = planes_of(words);
    let ours = project_exact(v.planes(), v.trits(), t).expect("no overflow in this regime");
    let theirs = crate_project(words, t);
    assert_eq!(
        ours.dot as u64,
        theirs.dot.to_bits(),
        "dot mismatch [{label}]"
    );
    assert_eq!(
        ours.dot2 as u64,
        theirs.dot2.to_bits(),
        "dot2 mismatch [{label}]"
    );
    assert_eq!(ours.mag, theirs.mag, "mag mismatch [{label}]");
}

// ---------------------------------------------------------------------------
// 1. The three shipped goldens.
// ---------------------------------------------------------------------------

#[test]
fn golden_delta_slot_is_bit_identical() {
    // Published golden slot: N=1024 trits, seed/cell 0xDE03, clock 0,
    // replica 1, tie 0.
    let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
    let v = planes_of(&words);
    let ours = project_exact(v.planes(), v.trits(), 0).unwrap();

    let (crate_slot, crate_dot, crate_dot2, crate_mag) = ternary_engine::delta_slot::golden_slot();
    assert_eq!(ours.dot as u64, crate_dot.to_bits(), "golden dot");
    assert_eq!(ours.dot2 as u64, crate_dot2.to_bits(), "golden dot2");
    assert_eq!(ours.mag, crate_mag, "golden mag");

    // Rebuild the 48-byte slot from OUR projections and require byte equality
    // with the published golden bytes.
    let our_slot = DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
    assert_eq!(
        our_slot, crate_slot,
        "DELTA_SLOT bytes from our projections"
    );
    assert_eq!(
        hex_encode(&our_slot),
        "0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000"
    );
    assert_eq!(
        hex_encode(&fnv1a128(&our_slot)),
        "da03cefe48c8a8ec22b27d60cccdee1a"
    );
}

#[test]
fn golden_matvec_file_is_bit_identical() {
    let (hex, bin) = read_golden("matvec_ternary");
    let nwords = 16usize;
    let n = nwords * TRITS_PER_WORD as usize;
    let alpha = Q32::from_frac(0x6000_0000);
    let xs = golden_xs(n);

    let mut our_bytes = Vec::with_capacity(32);
    for row in 0..4u32 {
        let words = golden_words(nwords, 0xDE04 + row);
        let v = planes_of(&words);
        let ours = matvec_alpha_exact(v.planes(), v.trits(), &xs, alpha).unwrap();
        let theirs = crate_matvec_alpha(&words, &xs, CrateQ32::from_frac(0x6000_0000));
        assert_eq!(ours.to_bits(), theirs.to_bits(), "matvec_alpha row {row}");
        our_bytes.extend_from_slice(&ours.to_bits().to_le_bytes());
    }
    assert_eq!(hex, hex_encode(&our_bytes), "matvec golden hex");
    assert_eq!(bin, our_bytes, "matvec golden bytes");
    assert_eq!(
        hex,
        "9376a42a030000000e90018b020000008e77fd9603000000df9138a300000000"
    );
    assert_eq!(
        hex_encode(&fnv1a128(&bin)),
        "cdc291b3a86300f4e54f08a1ed866bcf"
    );
}

#[test]
fn golden_delta_slot_file_is_bit_identical() {
    let (hex, bin) = read_golden("delta_slot_48_ternary");
    let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
    let v = planes_of(&words);
    let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
    let slot = DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
    assert_eq!(slot.len(), DELTA_SLOT_LEN);
    assert_eq!(hex, hex_encode(&slot), "delta slot golden hex");
    assert_eq!(bin, slot, "delta slot golden bytes");
    assert_eq!(
        hex,
        "0b00000003de000000000000000000006fb6e9ac090000000de81ff61900000000000000000000000100000000000000"
    );
}

// ---------------------------------------------------------------------------
// 2. Coverage of every published 0.2.0 integration test.
// ---------------------------------------------------------------------------

/// The 0.2.0 published integration-test names. The first 31 are the 0.1.0
/// suite, kept in the same order. The last four are the additive FNV
/// negative controls. Pinned here so a later release cannot silently change
/// the corpus under this gate.
const PUBLISHED_TESTS: [&str; 35] = [
    "add_sub_frac_match_u64_oracle",
    "code_to_weight_is_canonical",
    "constants_have_documented_values",
    "de03_slot_file_matches_recompute",
    "fnv1a128_gridclaw_wire_delta_slot_reference",
    "fnv1a128_receipt_matches_de03",
    "fnv1a128_standard_vectors",
    "gen_q8_is_deterministic_and_in_half_range",
    "golden_slot_field_layout_is_canonical",
    "golden_slot_matches_de03_byte_for_byte",
    "gru_is_deterministic_and_stable",
    "linear_forward_matches_i128_reference",
    "linear_forward_relu_matches_reference",
    "mag_word_counts_nonzero_trits",
    "matvec_file_matches_recompute_and_digest",
    "matvec_is_deterministic_and_alpha_scales",
    "matvec_matches_i64_oracle",
    "mlp_file_matches_recompute_and_digest",
    "mul_frac_matches_oracle",
    "mul_matches_i128_oracle",
    "ordering_and_sign",
    "project_matches_u64_oracle_across_tiles_and_steps",
    "relu_is_exact",
    "requant_matches_i128_reference",
    "requant_rounds_half_away_from_zero_and_saturates",
    "sigmoid_is_monotone_symmetric_and_bounded",
    "sigmoid_max_error_bounded_vs_f64",
    "tanh_is_odd_and_bounded",
    "tile_word_is_deterministic_and_never_emits_reserved_code",
    "wrapping_add_sub_neg_are_limb_two_complement",
    "zero_weight_gru_halves_hidden_state_exactly",
    "dropped_carry_term_changes_the_digest",
    "limb_algorithm_matches_u128_definition_on_pinned_inputs",
    "mutated_prime_changes_the_digest",
    "seeded_sweep_matches_independent_definition",
];

/// Whether a published test's data enters a kernel this crate reimplements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Both paths are run on the same data and must agree bit for bit.
    BitIdentical,
    /// The data never reaches the ternary kernel (dense Q8.24 path, GRU,
    /// activations, FNV receipt). The published crate's own suite is the
    /// authority for these; see RESULTS.md.
    NotTernary,
}

fn coverage_kind(name: &str) -> Kind {
    match name {
        "add_sub_frac_match_u64_oracle"
        | "code_to_weight_is_canonical"
        | "constants_have_documented_values"
        | "de03_slot_file_matches_recompute"
        | "fnv1a128_receipt_matches_de03"
        | "golden_slot_field_layout_is_canonical"
        | "golden_slot_matches_de03_byte_for_byte"
        | "mag_word_counts_nonzero_trits"
        | "matvec_file_matches_recompute_and_digest"
        | "matvec_is_deterministic_and_alpha_scales"
        | "matvec_matches_i64_oracle"
        | "mul_frac_matches_oracle"
        | "mul_matches_i128_oracle"
        | "ordering_and_sign"
        | "project_matches_u64_oracle_across_tiles_and_steps"
        | "tile_word_is_deterministic_and_never_emits_reserved_code"
        | "wrapping_add_sub_neg_are_limb_two_complement" => Kind::BitIdentical,
        "dropped_carry_term_changes_the_digest"
        | "fnv1a128_gridclaw_wire_delta_slot_reference"
        | "fnv1a128_standard_vectors"
        | "gen_q8_is_deterministic_and_in_half_range"
        | "limb_algorithm_matches_u128_definition_on_pinned_inputs"
        | "mutated_prime_changes_the_digest"
        | "seeded_sweep_matches_independent_definition"
        | "gru_is_deterministic_and_stable"
        | "linear_forward_matches_i128_reference"
        | "linear_forward_relu_matches_reference"
        | "mlp_file_matches_recompute_and_digest"
        | "relu_is_exact"
        | "requant_matches_i128_reference"
        | "requant_rounds_half_away_from_zero_and_saturates"
        | "sigmoid_is_monotone_symmetric_and_bounded"
        | "sigmoid_max_error_bounded_vs_f64"
        | "tanh_is_odd_and_bounded"
        | "zero_weight_gru_halves_hidden_state_exactly" => Kind::NotTernary,
        other => panic!("unclassified published test {other}"),
    }
}

#[test]
fn published_31_test_data_coverage() {
    let mut bit_identical = 0usize;
    let mut not_ternary = 0usize;

    for name in PUBLISHED_TESTS {
        match coverage_kind(name) {
            Kind::BitIdentical => {
                bit_identical += 1;
                run_bit_identical_case(name);
            }
            Kind::NotTernary => {
                not_ternary += 1;
            }
        }
    }

    assert_eq!(
        bit_identical + not_ternary,
        35,
        "every published 0.2.0 integration test is accounted for"
    );
    assert_eq!(bit_identical, 17, "bit-identical published tests");
    assert_eq!(not_ternary, 18, "published tests with no ternary data");
    println!("0.2.0 kernel-reaching published tests: {bit_identical}/{bit_identical}");
    println!("0.2.0 published integration tests accounted: 35/35");
}

/// Run the published test's own data through both paths.
fn run_bit_identical_case(name: &str) {
    match name {
        "tile_word_is_deterministic_and_never_emits_reserved_code" => {
            for seed in [0xDE03u32, 0x12345, 0, 0xFFFF_FFFF] {
                for base in [0u32, 16, 1024, 0xFFFF_FFF0] {
                    let a = tile_word(base, seed);
                    let b = tile_word(base, seed);
                    assert_eq!(a, b, "determinism");
                    let v = planes_of(&[a]);
                    for j in 0..TRITS_PER_WORD {
                        assert_ne!(trit_code(a, j), 3, "reserved code must not appear");
                        let weight = v.lane(j as usize);
                        assert_eq!(
                            weight as i32,
                            code_to_weight(trit_code(a, j)),
                            "lane weight"
                        );
                    }
                    // bitplane -> packed round trip is the identity
                    assert_eq!(encode(v.planes(), v.trits()), vec![a], "round trip");
                }
            }
        }
        "mag_word_counts_nonzero_trits" => {
            // The published mag counts every non-zero *code*, including the
            // reserved code 11; the bitplane counts non-zero *trits*. The two
            // differ by exactly the number of reserved codes in the word.
            let mut rng = Rng::new(0x6A6);
            for _ in 0..10_000 {
                let word = rng.next_u32();
                let reserved = (0..TRITS_PER_WORD)
                    .filter(|j| trit_code(word, *j) == 3)
                    .count() as u64;
                // strict decode must refuse the reserved code when present
                if reserved > 0 {
                    assert!(
                        decode(&[word], 16).is_err(),
                        "reserved code is refused by the strict decoder"
                    );
                }
                let lenient = decode_lenient(&[word], 16);
                assert_eq!(
                    mag_word(word) as u64,
                    lenient.nonzero_count() + reserved,
                    "mag semantics"
                );
            }
            assert_eq!(mag_word(0), 0);
            assert_eq!(mag_word(0x5555_5555), 16);
            assert_eq!(mag_word(0xAAAA_AAAA), 16);
            assert_eq!(mag_word(0xFFFF_FFFF), 16); // all reserved: counted non-zero
        }
        "code_to_weight_is_canonical" => {
            let w = [(0u32, 0i32), (1, 1), (2, -1), (3, 0)];
            for (code, expect) in w {
                assert_eq!(code_to_weight(code), expect);
                let v = decode_lenient(&[code], 1);
                assert_eq!(v.lane(0) as i32, expect, "bitplane lane weight");
            }
        }
        "project_matches_u64_oracle_across_tiles_and_steps" => {
            for &nwords in &[1usize, 3, 64, 1024] {
                let words = golden_words(nwords, 0xDE03);
                for &t in &[0u32, 1, 7, 10000] {
                    assert_project_identical(&words, t, &format!("project nwords={nwords} t={t}"));
                }
            }
        }
        "matvec_matches_i64_oracle" => {
            let mut rng = Rng::new(0x4E17);
            for &nwords in &[1usize, 2, 16, 64] {
                let n = nwords * TRITS_PER_WORD as usize;
                let words = golden_words(nwords, 0xDE04);
                let xs: Vec<u32> = (0..n).map(|_| rng.next_u32()).collect();
                assert_matvec_identical(&words, &xs, &format!("matvec nwords={nwords}"));
                // independent i64 oracle
                let mut acc: i64 = 0;
                for (w, &word) in words.iter().enumerate() {
                    for j in 0..TRITS_PER_WORD {
                        let x = xs[w * 16 + j as usize] as i64;
                        acc += match trit_code(word, j) {
                            1 => x,
                            2 => -x,
                            _ => 0,
                        };
                    }
                }
                let v = planes_of(&words);
                assert_eq!(matvec_exact(v.planes(), v.trits(), &xs).unwrap(), acc);
            }
        }
        "matvec_is_deterministic_and_alpha_scales" => {
            let words = golden_words(16, 0xDE04);
            let xs: Vec<u32> = (0..256u32).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
            assert_matvec_identical(&words, &xs, "alpha base");
            let v = planes_of(&words);
            let ours = matvec_exact(v.planes(), v.trits(), &xs).unwrap();
            let alpha = Q32::from_frac(0x6000_0000);
            let ours_scaled = matvec_alpha_exact(v.planes(), v.trits(), &xs, alpha).unwrap();
            let theirs_scaled = crate_matvec_alpha(&words, &xs, CrateQ32::from_frac(0x6000_0000));
            assert_eq!(
                ours_scaled.to_bits(),
                theirs_scaled.to_bits(),
                "alpha scaled"
            );
            assert_eq!(
                ours_scaled.to_bits(),
                (Q32::from_exact_units(ours) * alpha).to_bits()
            );
            let one = matvec_alpha_exact(v.planes(), v.trits(), &xs, Q32::ONE).unwrap();
            assert_eq!(one.to_bits(), ours as u64, "alpha = ONE is identity");
        }
        "golden_slot_matches_de03_byte_for_byte" => {
            let (crate_slot, crate_dot, crate_dot2, crate_mag) =
                ternary_engine::delta_slot::golden_slot();
            let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
            let v = planes_of(&words);
            let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
            assert_eq!(ours.dot as u64, crate_dot.to_bits());
            assert_eq!(ours.dot2 as u64, crate_dot2.to_bits());
            assert_eq!(ours.mag, crate_mag);
            let slot =
                DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
            assert_eq!(slot, crate_slot);
        }
        "golden_slot_field_layout_is_canonical" => {
            let (crate_slot, _, _, _) = ternary_engine::delta_slot::golden_slot();
            let d = DeltaSlot::from_le_bytes(&crate_slot);
            let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
            let v = planes_of(&words);
            let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
            // our projections are exactly the payload the slot layout carries
            assert_eq!(d.data_a, ours.dot as u64);
            assert_eq!(d.data_b, ours.dot2 as u64);
            assert_eq!(d.cmd_type, 11);
            assert_eq!(d.replica(), 1);
            assert_eq!(d.tie(), 0);
            assert_eq!(d.to_le_bytes(), crate_slot);
        }
        "fnv1a128_receipt_matches_de03" => {
            let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
            let v = planes_of(&words);
            let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
            let slot =
                DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
            assert_eq!(
                hex_encode(&fnv1a128(&slot)),
                "da03cefe48c8a8ec22b27d60cccdee1a"
            );
        }
        "de03_slot_file_matches_recompute" => {
            let (hex, bin) = read_golden("delta_slot_48_ternary");
            let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
            let v = planes_of(&words);
            let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
            let slot =
                DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
            assert_eq!(hex, hex_encode(&slot));
            assert_eq!(bin, slot);
        }
        "matvec_file_matches_recompute_and_digest" => {
            let (hex, bin) = read_golden("matvec_ternary");
            let xs = golden_xs(16 * TRITS_PER_WORD as usize);
            let alpha = Q32::from_frac(0x6000_0000);
            let mut bytes = Vec::new();
            for row in 0..4u32 {
                let words = golden_words(16, 0xDE04 + row);
                let v = planes_of(&words);
                let ours = matvec_alpha_exact(v.planes(), v.trits(), &xs, alpha).unwrap();
                bytes.extend_from_slice(&ours.to_bits().to_le_bytes());
            }
            assert_eq!(hex, hex_encode(&bytes));
            assert_eq!(bin, bytes);
        }
        "add_sub_frac_match_u64_oracle" => {
            let mut rng = Rng::new(0xADD5);
            let edges = [
                CrateQ32::ZERO,
                CrateQ32::ONE,
                CrateQ32::MAX,
                CrateQ32::MIN,
                CrateQ32::HALF,
                CrateQ32::NEG_ONE,
                CrateQ32::from_bits(0xFFFF_FFFF_FFFF_FFFF),
                CrateQ32::from_bits(0x8000_0000_0000_0000),
            ];
            for &a in &edges {
                for f in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
                    let mut ours = Q32::from_bits(a.to_bits());
                    ours.add_frac(f);
                    let mut theirs = a;
                    theirs.add_frac(f);
                    assert_eq!(ours.to_bits(), theirs.to_bits(), "add_frac {a:?} {f:#x}");
                    assert_eq!(
                        ours.to_bits(),
                        a.to_bits().wrapping_add(f as u64),
                        "u64 oracle add"
                    );

                    let mut ours = Q32::from_bits(a.to_bits());
                    ours.sub_frac(f);
                    let mut theirs = a;
                    theirs.sub_frac(f);
                    assert_eq!(ours.to_bits(), theirs.to_bits(), "sub_frac {a:?} {f:#x}");
                    assert_eq!(
                        ours.to_bits(),
                        a.to_bits().wrapping_sub(f as u64),
                        "u64 oracle sub"
                    );
                }
            }
            for _ in 0..100_000 {
                let bits = rng.next_u64();
                let f = rng.next_u32();
                let a = CrateQ32::from_bits(bits);
                let mut ours = Q32::from_bits(bits);
                ours.add_frac(f);
                let mut theirs = a;
                theirs.add_frac(f);
                assert_eq!(ours.to_bits(), theirs.to_bits(), "add_frac random");
                let mut ours = Q32::from_bits(bits);
                ours.sub_frac(f);
                let mut theirs = a;
                theirs.sub_frac(f);
                assert_eq!(ours.to_bits(), theirs.to_bits(), "sub_frac random");
            }
        }
        "mul_matches_i128_oracle" => {
            let mut rng = Rng::new(0x4D55_4C00);
            let edges = [
                CrateQ32::ZERO,
                CrateQ32::ONE,
                CrateQ32::NEG_ONE,
                CrateQ32::HALF,
                CrateQ32::MIN,
                CrateQ32::MAX,
                CrateQ32::from_bits(0x0000_0000_8000_0000),
                CrateQ32::from_bits(0xFFFF_FFFF_8000_0000),
                CrateQ32::from_bits(0x0000_0001_0000_0000),
                CrateQ32::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            ];
            for &a in &edges {
                for &b in &edges {
                    let ours = Q32::from_bits(a.to_bits()) * Q32::from_bits(b.to_bits());
                    let theirs = a * b;
                    assert_eq!(ours.to_bits(), theirs.to_bits(), "mul {a:?} * {b:?}");
                }
            }
            for _ in 0..50_000 {
                let a = CrateQ32::from_bits(rng.next_u64());
                let b = CrateQ32::from_bits(rng.next_u64());
                let ours = Q32::from_bits(a.to_bits()) * Q32::from_bits(b.to_bits());
                let theirs = a * b;
                assert_eq!(ours.to_bits(), theirs.to_bits(), "mul random");
            }
        }
        "mul_frac_matches_oracle" => {
            let mut rng = Rng::new(0xFACC);
            for _ in 0..50_000 {
                let a = CrateQ32::from_bits(rng.next_u64());
                let f = rng.next_u32();
                let ours = Q32::from_bits(a.to_bits()) * Q32::from_frac(f);
                let theirs = a.mul_frac(f);
                assert_eq!(ours.to_bits(), theirs.to_bits(), "mul_frac");
            }
        }
        "wrapping_add_sub_neg_are_limb_two_complement" => {
            let mut rng = Rng::new(0x0BAD);
            for _ in 0..50_000 {
                let a = CrateQ32::from_bits(rng.next_u64());
                let b = CrateQ32::from_bits(rng.next_u64());
                let ours_a = Q32::from_bits(a.to_bits());
                let ours_b = Q32::from_bits(b.to_bits());
                assert_eq!(
                    ours_a.wrapping_add(ours_b).to_bits(),
                    a.wrapping_add(b).to_bits()
                );
                assert_eq!(
                    ours_a.wrapping_sub(ours_b).to_bits(),
                    a.wrapping_sub(b).to_bits()
                );
                assert_eq!(ours_a.wrapping_neg().to_bits(), a.wrapping_neg().to_bits());
            }
            // add_frac accumulates exactly like repeated wrapping_add
            let mut acc = Q32::ZERO;
            for i in 0..1000u32 {
                acc.add_frac(i);
            }
            let mut ref_acc = CrateQ32::ZERO;
            for i in 0..1000u32 {
                ref_acc = ref_acc.wrapping_add(CrateQ32::from_frac(i));
            }
            assert_eq!(acc.to_bits(), ref_acc.to_bits());
        }
        "ordering_and_sign" => {
            let pairs = [
                (CrateQ32::NEG_ONE, CrateQ32::ZERO),
                (CrateQ32::ZERO, CrateQ32::ONE),
                (CrateQ32::HALF, CrateQ32::ONE),
                (CrateQ32::MIN, CrateQ32::MAX),
                (CrateQ32::from_i32(-5), CrateQ32::from_i32(3)),
            ];
            for (a, b) in pairs {
                let ours_a = Q32::from_bits(a.to_bits());
                let ours_b = Q32::from_bits(b.to_bits());
                assert_eq!(ours_a < ours_b, a < b, "ordering");
                assert_eq!(ours_a.is_negative(), a.is_negative(), "sign");
            }
        }
        "constants_have_documented_values" => {
            assert_eq!(Q32::ONE.to_bits(), CrateQ32::ONE.to_bits());
            assert_eq!(Q32::HALF.to_bits(), CrateQ32::HALF.to_bits());
            assert_eq!(Q32::NEG_ONE.to_bits(), CrateQ32::NEG_ONE.to_bits());
            assert_eq!(Q32::MIN.to_bits(), CrateQ32::MIN.to_bits());
            assert_eq!(Q32::MAX.to_bits(), CrateQ32::MAX.to_bits());
            assert_eq!(
                Q32::from_i32(42).to_bits(),
                CrateQ32::from_i32(42).to_bits()
            );
            assert_eq!(
                Q32::from_i32(-1).to_bits(),
                CrateQ32::from_i32(-1).to_bits()
            );
        }
        other => panic!("no bit-identical case for {other}"),
    }
}

// ---------------------------------------------------------------------------
// 3. The differential: 100,000 seeded random pairs.
// ---------------------------------------------------------------------------

/// Seed of the differential sweep (see `seeds.json`).
const DIFFERENTIAL_SEED: u64 = 0xB175_EED0_0123_4567;
/// Number of random pairs in the differential sweep.
const DIFFERENTIAL_CASES: usize = 100_000;

#[test]
fn random_differential_100k_pairs() {
    let mut rng = Rng::new(DIFFERENTIAL_SEED);
    let mut matched = 0usize;
    for case in 0..DIFFERENTIAL_CASES {
        // widths (in trits) sampled from a fixed ladder
        let nwords = match case % 5 {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            _ => 16,
        };
        let trits = nwords * TRITS_PER_WORD as usize;

        // density modes: valid codes drawn uniformly, all-zero, all-plus,
        // all-minus, sparse
        let words: Vec<u32> = match case % 7 {
            0 => vec![0u32; nwords],
            1 => vec![0x5555_5555u32; nwords],
            2 => vec![0xAAAA_AAAAu32; nwords],
            3 => (0..nwords).map(|_| random_valid_word(&mut rng)).collect(),
            4 => (0..nwords)
                .map(|_| {
                    let mut w = 0u32;
                    for j in 0..TRITS_PER_WORD {
                        if rng.next_u32() % 8 == 0 {
                            w |= 1u32 << (2 * j);
                        } else if rng.next_u32() % 16 == 0 {
                            w |= 2u32 << (2 * j);
                        }
                    }
                    w
                })
                .collect(),
            5 => golden_words(nwords, 0xDE04 + (case as u32 % 4)),
            _ => (0..nwords).map(|_| random_valid_word(&mut rng)).collect(),
        };

        // inputs: mostly random, sometimes saturated
        let xs: Vec<u32> = (0..trits)
            .map(|_| match case % 5 {
                0 => rng.next_u32(),
                1 => 0xFFFF_FFFF,
                2 => 0,
                3 => rng.next_u32() & 0xFFFF,
                _ => rng.next_u32(),
            })
            .collect();

        // occasional length mismatch (the published matvec truncates to the
        // shorter of xs and the word count)
        let xs_short: Vec<u32> = if case % 11 == 0 {
            xs[..trits / 2].to_vec()
        } else {
            xs.clone()
        };

        let v = planes_of(&words);
        let ours = matvec_exact(v.planes(), v.trits(), &xs_short).unwrap();
        let theirs = crate_matvec(&words, &xs_short);
        assert_eq!(
            ours as u64,
            theirs.to_bits(),
            "differential case {case}: ours={ours:#018x} crate={:#018x} words={words:?} xs={xs_short:?}",
            theirs.to_bits()
        );

        // the projection path on the same data
        let t = (case % 1000) as u32;
        assert_project_identical(&words, t, &format!("differential case {case}"));
        matched += 1;
    }
    println!("0.2.0: {matched}/{DIFFERENTIAL_CASES}");
    assert_eq!(matched, DIFFERENTIAL_CASES);
}

// ---------------------------------------------------------------------------
// 4. Reserved-code semantics: pinned, not glossed over.
// ---------------------------------------------------------------------------

#[test]
fn reserved_code_semantics_are_pinned() {
    // A word whose trit 0 is the reserved code 11.
    let word = 0b11u32 | (1u32 << 2) | (2u32 << 4);

    // (a) strict decode refuses it, with the offending position.
    match decode(&[word], 16) {
        Err(DecodeError::ReservedCode { word: w, trit }) => {
            assert_eq!((w, trit), (0, 0));
        }
        other => panic!("strict decode must refuse the reserved code, got {other:?}"),
    }

    // (b) lenient decode reads it as the zero trit, which is exactly what the
    //     published matvec does with code 11.
    let v = decode_lenient(&[word], 16);
    assert_eq!(v.lane(0), 0);
    let ours = matvec_exact(v.planes(), v.trits(), &[0xFFFF_FFFF; 16]).unwrap();
    let theirs = crate_matvec(&[word], &[0xFFFF_FFFF; 16]);
    assert_eq!(
        ours as u64,
        theirs.to_bits(),
        "reserved code contributes nothing to the dot"
    );

    // (c) the published mag counts the reserved code as NON-zero; the bitplane
    //     counts non-zero trits. The two differ by exactly the reserved count.
    let reserved = (0..TRITS_PER_WORD)
        .filter(|j| trit_code(word, *j) == 3)
        .count() as u64;
    assert_eq!(reserved, 1);
    assert_eq!(mag_word(word) as u64, v.nonzero_count() + reserved);

    // (d) the published code_to_weight also reads the reserved code as 0.
    assert_eq!(code_to_weight(3), 0);
}
