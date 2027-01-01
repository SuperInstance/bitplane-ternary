//! Regression fixture: the 0.1.0 oracle the published crate was gated
//! against. crates.io sha256
//! 81ace589bce57af06686f1f50e36e07b267a3c55d19a3f306b0190f1025944ac.
//!
//! The live gate is `tests/parity.rs` against 0.2.0. This file keeps the
//! 0.1.0 comparison, including the 100,000 seeded pairs.

mod common;

use std::fs;
use std::path::PathBuf;

use bitplane_ternary::encode::decode;
use bitplane_ternary::plane::TernaryVec;
use bitplane_ternary::q32::Q32;
use bitplane_ternary::swar::{matvec_alpha_exact, matvec_exact, project_exact};

use common::{random_valid_word, Rng};

use ternary_engine_q32_v010::delta_slot::{DeltaSlot, DELTA_SLOT_LEN};
use ternary_engine_q32_v010::hash::{fnv1a128, splitmix32};
use ternary_engine_q32_v010::q32::Q32 as CrateQ32;
use ternary_engine_q32_v010::ternary::{
    matvec as crate_matvec, matvec_alpha as crate_matvec_alpha, project as crate_project,
    tile_word, TRITS_PER_WORD,
};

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

fn golden_words(nwords: usize, seed: u32) -> Vec<u32> {
    (0..nwords)
        .map(|w| tile_word((w as u32) * TRITS_PER_WORD, seed))
        .collect()
}

fn golden_xs(n: usize) -> Vec<u32> {
    (0..n).map(|i| splitmix32(0xE000 + i as u32)).collect()
}

fn planes_of(words: &[u32]) -> TernaryVec {
    let trits = words.len() * TRITS_PER_WORD as usize;
    decode(words, trits).expect("published tile words never carry the reserved code")
}

fn assert_matvec_identical(words: &[u32], xs: &[u32], label: &str) {
    let v = planes_of(words);
    let ours = matvec_exact(v.planes(), v.trits(), xs).expect("no overflow in this regime");
    let theirs = crate_matvec(words, xs);
    assert_eq!(
        ours as u64,
        theirs.to_bits(),
        "0.1.0 matvec mismatch [{label}]"
    );
}

fn assert_project_identical(words: &[u32], t: u32, label: &str) {
    let v = planes_of(words);
    let ours = project_exact(v.planes(), v.trits(), t).expect("no overflow in this regime");
    let theirs = crate_project(words, t);
    assert_eq!(ours.dot as u64, theirs.dot.to_bits(), "0.1.0 dot [{label}]");
    assert_eq!(
        ours.dot2 as u64,
        theirs.dot2.to_bits(),
        "0.1.0 dot2 [{label}]"
    );
    assert_eq!(ours.mag, theirs.mag, "0.1.0 mag [{label}]");
}

#[test]
fn v010_golden_delta_slot_is_bit_identical() {
    let words = golden_words(1024 / TRITS_PER_WORD as usize, 0xDE03);
    let v = planes_of(&words);
    let ours = project_exact(v.planes(), v.trits(), 0).unwrap();
    let (crate_slot, crate_dot, crate_dot2, crate_mag) =
        ternary_engine_q32_v010::delta_slot::golden_slot();
    assert_eq!(ours.dot as u64, crate_dot.to_bits());
    assert_eq!(ours.dot2 as u64, crate_dot2.to_bits());
    assert_eq!(ours.mag, crate_mag);
    let our_slot = DeltaSlot::new(0xDE03, 0, ours.dot as u64, ours.dot2 as u64, 0, 1).to_le_bytes();
    assert_eq!(our_slot, crate_slot);
    assert_eq!(our_slot.len(), DELTA_SLOT_LEN);
    let (hex, bin) = read_golden("delta_slot_48_ternary");
    assert_eq!(hex, hex_encode(&our_slot));
    assert_eq!(bin, our_slot);
    assert_eq!(
        hex_encode(&fnv1a128(&our_slot)),
        "da03cefe48c8a8ec22b27d60cccdee1a"
    );
}

#[test]
fn v010_golden_matvec_file_is_bit_identical() {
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
        assert_eq!(
            ours.to_bits(),
            theirs.to_bits(),
            "0.1.0 matvec_alpha row {row}"
        );
        our_bytes.extend_from_slice(&ours.to_bits().to_le_bytes());
    }
    assert_eq!(hex, hex_encode(&our_bytes));
    assert_eq!(bin, our_bytes);
}

const DIFFERENTIAL_SEED: u64 = 0xB175_EED0_0123_4567;
const DIFFERENTIAL_CASES: usize = 100_000;

#[test]
fn v010_random_differential_100k_pairs() {
    let mut rng = Rng::new(DIFFERENTIAL_SEED);
    let mut matched = 0usize;
    for case in 0..DIFFERENTIAL_CASES {
        let nwords = match case % 5 {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            _ => 16,
        };
        let trits = nwords * TRITS_PER_WORD as usize;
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
        let xs: Vec<u32> = (0..trits)
            .map(|_| match case % 5 {
                0 => rng.next_u32(),
                1 => 0xFFFF_FFFF,
                2 => 0,
                3 => rng.next_u32() & 0xFFFF,
                _ => rng.next_u32(),
            })
            .collect();
        let xs_short: Vec<u32> = if case % 11 == 0 {
            xs[..trits / 2].to_vec()
        } else {
            xs.clone()
        };
        assert_matvec_identical(&words, &xs_short, &format!("differential case {case}"));
        let t = (case % 1000) as u32;
        assert_project_identical(&words, t, &format!("differential case {case}"));
        matched += 1;
    }
    println!("0.1.0: {matched}/{DIFFERENTIAL_CASES}");
    assert_eq!(matched, DIFFERENTIAL_CASES);
}
