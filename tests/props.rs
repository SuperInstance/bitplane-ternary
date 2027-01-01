//! Properties, not examples:
//!
//! * the order-independence lemma (brute, across seeds and widths),
//! * the `mod 2^64` accumulator lemma,
//! * the signed-popcount identity,
//! * the typed disjointness invariant,
//! * the packed <-> bitplane round trip.
//!
//! Every case count is printed so RESULTS.md can quote a number rather than a
//! claim.

mod common;

use bitplane_ternary::encode::{decode, decode_lenient, encode, trit_code};
use bitplane_ternary::plane::BitPlane;
use bitplane_ternary::q32::Q32;
use bitplane_ternary::swar::{masked_dot, matvec_exact};

use common::{random_valid_word, Rng};

use ternary_engine::q32::Q32 as CrateQ32;
use ternary_engine::ternary::{matvec as crate_matvec, tile_word, TRITS_PER_WORD};

/// Seed of the order-independence sweep (see `seeds.json`).
const ORDER_SEED: u64 = 0x011D_E7EE_5EED_0001;
/// Seed of the accumulator-lemma sweep.
const ACCUM_SEED: u64 = 0xACC0_0000_0000_0001;
/// Seed of the identity/invariant sweeps.
const IDENTITY_SEED: u64 = 0x1D3E_0000_0000_0001;

fn rand_perm(rng: &mut Rng, n: usize) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        p.swap(i, j);
    }
    p
}

/// Rebuild the (word, xs) pair list with a random permutation of the pairs and
/// a random permutation of the 16 lanes inside each pair. The *multiset* of
/// (trit, input) terms is unchanged -- only the order of accumulation moves.
fn permute_terms(rng: &mut Rng, words: &[u32], xs: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let nwords = words.len();
    let mut pairs: Vec<(u32, Vec<u32>)> = Vec::with_capacity(nwords);
    for (w, &word) in words.iter().enumerate() {
        let t = TRITS_PER_WORD as usize;
        pairs.push((word, xs[w * t..(w + 1) * t].to_vec()));
    }
    for i in (1..nwords).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        pairs.swap(i, j);
    }
    let mut out_words = Vec::with_capacity(nwords);
    let mut out_xs = Vec::with_capacity(nwords * TRITS_PER_WORD as usize);
    for (word, chunk) in pairs {
        let perm = rand_perm(rng, TRITS_PER_WORD as usize);
        let mut new_word = 0u32;
        let mut new_chunk = Vec::with_capacity(TRITS_PER_WORD as usize);
        for (dst, &src) in perm.iter().enumerate() {
            let code = trit_code(word, src as u32);
            new_word |= code << (2 * dst);
            new_chunk.push(chunk[src]);
        }
        out_words.push(new_word);
        out_xs.extend_from_slice(&new_chunk);
    }
    (out_words, out_xs)
}

/// THE ORDER-INDEPENDENCE LEMMA, brute force.
///
/// Formulation certified here:
///
/// > The published crate's `matvec` output is a function of the **multiset**
/// > of `(trit, input)` terms only. Permuting the terms -- permuting the
/// > words, permuting the lanes inside the words, or both -- leaves the output
/// > bit-identical.
///
/// The mechanism is that the published accumulator's `add_frac` / `sub_frac`
/// are exactly the 64-bit `wrapping_add` / `wrapping_sub` of the
/// zero-extended addend (verified in `accumulator_is_mod_2_64` below), and
/// addition in `Z / 2^64 Z` is commutative and associative. This crate does
/// not *assume* that: it brute-forces it, and it brute-forces the same
/// property for its own checked accumulator.
#[test]
fn order_independence_of_the_accumulation() {
    let mut rng = Rng::new(ORDER_SEED);
    let mut cases = 0usize;
    let mut permutations = 0usize;

    for case in 0..600u64 {
        let nwords = match case % 6 {
            0 => 1,
            1 => 2,
            2 => 4,
            3 => 8,
            4 => 16,
            _ => 32,
        };
        let trits = nwords * TRITS_PER_WORD as usize;
        let words: Vec<u32> = (0..nwords)
            .map(|w| tile_word((w as u32) * TRITS_PER_WORD, 0xDE03 + (case as u32 % 5)))
            .collect();
        let _ = trits;
        let xs: Vec<u32> = (0..nwords * TRITS_PER_WORD as usize)
            .map(|_| match case % 4 {
                0 => rng.next_u32(),
                1 => 0xFFFF_FFFF,
                2 => 0,
                _ => rng.next_u32() & 0x0000_FFFF,
            })
            .collect();

        let base_crate = crate_matvec(&words, &xs).to_bits();
        let v = decode(&words, nwords * TRITS_PER_WORD as usize).unwrap();
        let base_ours = matvec_exact(v.planes(), v.trits(), &xs).unwrap() as u64;
        assert_eq!(
            base_ours, base_crate,
            "case {case}: checked path vs published path"
        );

        for _ in 0..8 {
            let (pw, px) = permute_terms(&mut rng, &words, &xs);
            let perm_crate = crate_matvec(&pw, &px).to_bits();
            assert_eq!(
                perm_crate, base_crate,
                "case {case}: published accumulation is not order-independent"
            );
            let pv = decode(&pw, nwords * TRITS_PER_WORD as usize).unwrap();
            let perm_ours = matvec_exact(pv.planes(), pv.trits(), &px).unwrap() as u64;
            assert_eq!(
                perm_ours, base_ours,
                "case {case}: checked path is not order-independent"
            );
            permutations += 1;
        }
        cases += 1;
    }

    println!("order independence: {cases} cases, {permutations} permutations");
    assert!(cases == 600 && permutations == 4800);
}

/// The `mod 2^64` accumulator lemma, brute force.
///
/// `add_frac(f)` / `sub_frac(f)` on the published Q32 are exactly the
/// 64-bit `wrapping_add` / `wrapping_sub` of the zero-extended addend.
/// That is the statement that makes the crate's matvec equal to
/// `(sum_pos x - sum_neg x) mod 2^64`, and therefore order-independent.
///
/// The sweep includes values that **wrap**: the accumulator is seeded near the
/// top of the range and the terms are large, so the sum crosses `2^64` and the
/// order of the additions is exercised in the wrapping regime -- which a
/// matvec over `u32` inputs cannot reach (see RESULTS.md: reaching the wrap
/// in a matvec needs `>= 2^31` lanes).
#[test]
fn accumulator_is_mod_2_64() {
    let mut rng = Rng::new(ACCUM_SEED);
    let mut cases = 0usize;

    let edges = [
        CrateQ32::ZERO,
        CrateQ32::ONE,
        CrateQ32::MAX,
        CrateQ32::MIN,
        CrateQ32::HALF,
        CrateQ32::NEG_ONE,
        CrateQ32::from_bits(0xFFFF_FFFF_FFFF_FFFF),
        CrateQ32::from_bits(0x8000_0000_0000_0000),
        CrateQ32::from_bits(0x7FFF_FFFF_FFFF_FFFF),
    ];

    for &a in &edges {
        for f in [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF] {
            let mut ours = Q32::from_bits(a.to_bits());
            ours.add_frac(f);
            let mut theirs = a;
            theirs.add_frac(f);
            assert_eq!(ours.to_bits(), theirs.to_bits(), "add_frac");
            assert_eq!(
                ours.to_bits(),
                a.to_bits().wrapping_add(f as u64),
                "add_frac oracle"
            );

            let mut ours = Q32::from_bits(a.to_bits());
            ours.sub_frac(f);
            let mut theirs = a;
            theirs.sub_frac(f);
            assert_eq!(ours.to_bits(), theirs.to_bits(), "sub_frac");
            assert_eq!(
                ours.to_bits(),
                a.to_bits().wrapping_sub(f as u64),
                "sub_frac oracle"
            );
            cases += 2;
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
        cases += 2;
    }

    // Order independence IN THE WRAPPING REGIME: seed the accumulator near the
    // top of the range and permute large terms.
    for _ in 0..2_000 {
        let seed_bits = rng.next_u64() | (1u64 << 63); // negative start
        let n = 1 + (rng.next_u32() as usize % 64);
        let mut terms: Vec<(bool, u32)> = Vec::with_capacity(n);
        for _ in 0..n {
            terms.push((rng.next_u32() % 2 == 0, rng.next_u32()));
        }
        let apply = |order: &[(bool, u32)]| -> u64 {
            let mut acc = CrateQ32::from_bits(seed_bits);
            for &(add, f) in order {
                if add {
                    acc.add_frac(f);
                } else {
                    acc.sub_frac(f);
                }
            }
            acc.to_bits()
        };
        let base = apply(&terms);
        for _ in 0..4 {
            let p = rand_perm(&mut rng, n);
            let permuted: Vec<(bool, u32)> = p.iter().map(|&i| terms[i]).collect();
            assert_eq!(
                apply(&permuted),
                base,
                "wrapping accumulator is not order-independent"
            );
            cases += 1;
        }
    }

    println!("accumulator mod 2^64 lemma: {cases} checks");
}

/// The signed-popcount identity, against a naive per-lane sum.
#[test]
fn masked_dot_identity_holds() {
    let mut rng = Rng::new(IDENTITY_SEED);
    let mut cases = 0usize;
    for _ in 0..20_000 {
        let mut weights = [0i8; 64];
        for w in weights.iter_mut() {
            *w = match rng.next_u32() % 3 {
                0 => 0i8,
                1 => 1,
                _ => -1,
            };
        }
        let plane = BitPlane::from_weights(&weights).unwrap();
        let mask = rng.next_u64();
        let fast = masked_dot(&plane, mask);
        let mut naive = 0i64;
        for (i, &w) in weights.iter().enumerate() {
            if mask & (1u64 << i) != 0 {
                naive += w as i64;
            }
        }
        assert_eq!(fast, naive, "signed popcount identity");
        // the alternative form: 2 * popcount(pos & x) - nz
        let nz = (plane.nonzero() & mask).count_ones() as i64;
        assert_eq!(fast, 2 * (plane.pos() & mask).count_ones() as i64 - nz);
        cases += 1;
    }
    println!("signed-popcount identity: {cases} cases");
}

/// The disjointness invariant is typed, and survives mutation.
#[test]
fn disjointness_invariant_is_enforced() {
    let mut rng = Rng::new(IDENTITY_SEED ^ 0x5555);
    // construction refuses overlap
    assert!(BitPlane::new(0b1010, 0b0010).is_none());
    assert_eq!(
        BitPlane::try_new(0b1010, 0b0010),
        Err(bitplane_ternary::plane::PlaneError::Overlap {
            pos: 0b1010,
            neg: 0b0010
        })
    );
    assert!(BitPlane::new(0b1010, 0b0101).is_some());

    // random lane mutation never produces an overlap
    let mut cases = 0usize;
    for _ in 0..2_000 {
        let mut v = bitplane_ternary::plane::TernaryVec::with_trits(64);
        for _ in 0..32 {
            let i = (rng.next_u32() as usize) % 64;
            let w = match rng.next_u32() % 3 {
                0 => 0i8,
                1 => 1,
                _ => -1,
            };
            v.set_lane(i, w).unwrap();
            for p in v.planes() {
                assert_eq!(p.pos() & p.neg(), 0, "disjointness broken");
            }
            cases += 1;
        }
    }
    println!("disjointness invariant: {cases} mutations");
}

/// packed words -> bitplanes -> packed words is the identity.
#[test]
fn packed_round_trip_is_identity() {
    let mut rng = Rng::new(IDENTITY_SEED ^ 0x1234);
    let mut cases = 0usize;
    for _ in 0..20_000 {
        let nwords = 1 + (rng.next_u32() as usize % 8);
        let words: Vec<u32> = (0..nwords).map(|_| random_valid_word(&mut rng)).collect();
        let trits = nwords * TRITS_PER_WORD as usize;
        let v = decode(&words, trits).unwrap();
        assert_eq!(encode(v.planes(), trits), words, "round trip");
        cases += 1;
    }
    println!("packed round trip: {cases} cases");
}

/// The lenient decoder matches the published matvec on reserved codes, and the
/// strict decoder refuses them.
#[test]
fn reserved_code_paths_agree_with_the_published_crate() {
    let mut rng = Rng::new(IDENTITY_SEED ^ 0x9ABC);
    let mut cases = 0usize;
    for _ in 0..20_000 {
        let word = rng.next_u32(); // may carry reserved codes
        let xs: Vec<u32> = (0..TRITS_PER_WORD as usize)
            .map(|_| rng.next_u32())
            .collect();
        let strict = decode(&[word], 16);
        let has_reserved = (0..TRITS_PER_WORD).any(|j| trit_code(word, j) == 3);
        assert_eq!(
            strict.is_err(),
            has_reserved,
            "strict decode refuses exactly the reserved codes"
        );
        let lenient = decode_lenient(&[word], 16);
        let ours = matvec_exact(lenient.planes(), lenient.trits(), &xs).unwrap();
        let theirs = crate_matvec(&[word], &xs);
        assert_eq!(
            ours as u64,
            theirs.to_bits(),
            "lenient decode matches the published matvec"
        );
        cases += 1;
    }
    println!("reserved-code paths: {cases} cases");
}
