//! Conversion between the published crate's 2-bit packed trit words and this
//! crate's dual bitplanes.
//!
//! The published format (ternary-engine-q32 0.1.0) packs 16 trits per u32,
//! little-endian trit order, with codes 00 = 0, 01 = +1, 10 = -1,
//! 11 = reserved. The reserved code is **not a trit**: the published crate's
//! matvec treats it as weight 0, while its mag_word counts it as *non-zero*.
//! Those two semantics cannot both be reproduced by a disjoint dual bitplane
//! (two disjoint masks have exactly three states), so this module is explicit
//! about it:
//!
//! * [decode] is **strict**: a reserved code is a typed error.
//! * [decode_lenient] reads a reserved code as the zero trit, which matches
//!   the published matvec exactly; the mag semantics differ and are pinned by a
//!   dedicated test rather than glossed over.
//!
//! The decode is SWAR: the two halves of the 2-bit codes are separated with
//! four masks and gathered into dense lane masks by a five-step bit compaction,
//! so a 16-trit word becomes a 16-bit pos mask and a 16-bit neg mask without
//! a per-trit loop.

use alloc::vec::Vec;

use crate::plane::{BitPlane, PlaneError, TernaryVec, LANES_PER_PLANE};

/// Number of trits packed into one u32 word by the published crate.
pub const TRITS_PER_WORD: usize = 16;

/// Why a packed word could not be decoded into bitplanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The reserved 2-bit code 11 was present. It is not a trit: the
    /// published crate's matvec reads it as 0, its mag_word counts it as
    /// non-zero.
    ReservedCode {
        /// Index of the offending word.
        word: usize,
        /// Index of the offending trit inside the word.
        trit: u32,
    },
    /// The requested trit count does not fit in the supplied words.
    LengthMismatch {
        /// Requested number of trits.
        trits: usize,
        /// Number of words supplied.
        words: usize,
    },
}

/// The 2-bit code of trit j inside a packed word.
#[inline]
pub const fn trit_code(word: u32, j: u32) -> u32 {
    (word >> (2 * j)) & 3
}

/// Compact the even-position bits of a 32-bit word into a dense 16-bit mask.
///
/// The published 2-bit packing puts a trit code at bit positions 2j and 2j+1.
/// The dual bitplane wants one bit per lane, so the two halves of the codes
/// have to be gathered. This is the classic five-step SWAR gather; it is exact
/// (no bit is invented or dropped).
#[inline]
fn compact_even(x: u32) -> u16 {
    let mut x = x & 0x5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF;
    x as u16
}

/// The (+1, -1, reserved) masks of one packed word, in dense lane order.
///
/// * the low half of a code is bit 2j, the high half is bit 2j+1
/// * code 01 = +1 -> low set, high clear
/// * code 10 = -1 -> low clear, high set
/// * code 11 = reserved -> both set
/// * code 00 = 0 -> neither
#[inline]
pub fn word_masks(word: u32) -> (u16, u16, u16) {
    let lo = word & 0x5555_5555;
    let hi = (word >> 1) & 0x5555_5555;
    let pos = compact_even(lo & !hi);
    let neg = compact_even(!lo & hi);
    let reserved = compact_even(lo & hi);
    (pos, neg, reserved)
}

/// The mask of the meaningful lanes of the n-th trit of a word.
#[inline]
fn valid_mask(n: usize) -> u16 {
    if n >= TRITS_PER_WORD {
        0xFFFF
    } else {
        (1u16 << n) - 1
    }
}

/// Decode packed words into bitplanes, **rejecting** the reserved code.
///
/// trits is the number of meaningful trits; it must not exceed
/// 16 * words.len().
pub fn decode(words: &[u32], trits: usize) -> Result<TernaryVec, DecodeError> {
    let mut planes = Vec::new();
    decode_into(&mut planes, words, trits)?;
    Ok(TernaryVec::from_planes(planes, trits))
}

/// Decode packed words into an existing buffer of bitplanes.
///
/// The buffer is resized and cleared; nothing is allocated when it already has
/// room. This is the path an inference loop wants: the weights are decoded
/// once into a resident buffer and then used for every matvec, so the decode
/// cost is amortised instead of paid per call.
pub fn decode_into(
    out: &mut Vec<BitPlane>,
    words: &[u32],
    trits: usize,
) -> Result<(), DecodeError> {
    if trits > words.len() * TRITS_PER_WORD {
        return Err(DecodeError::LengthMismatch {
            trits,
            words: words.len(),
        });
    }
    let blocks = (trits + LANES_PER_PLANE - 1) / LANES_PER_PLANE;
    out.clear();
    out.resize(blocks, BitPlane::default());
    for (w, &word) in words.iter().enumerate() {
        let base = w * TRITS_PER_WORD;
        if base >= trits {
            break;
        }
        let (pos16, neg16, reserved) = word_masks(word);
        let valid = valid_mask(trits - base);
        let reserved = reserved & valid;
        if reserved != 0 {
            return Err(DecodeError::ReservedCode {
                word: w,
                trit: reserved.trailing_zeros(),
            });
        }
        let block = base / LANES_PER_PLANE;
        if block >= blocks {
            break;
        }
        let shift = base % LANES_PER_PLANE;
        let window = 0xFFFFu64 << shift;
        let p = out[block];
        let pos = (p.pos() & !window) | (((pos16 & valid) as u64) << shift);
        let neg = (p.neg() & !window) | (((neg16 & valid) as u64) << shift);
        out[block] = BitPlane::try_new(pos, neg)
            .map_err(|_| DecodeError::ReservedCode { word: w, trit: 0 })?;
    }
    Ok(())
}

/// Decode packed words into bitplanes, reading the reserved code 11 as the
/// zero trit.
///
/// This matches the published crate's matvec bit for bit (code 3 contributes
/// nothing to the dot product). It does **not** match its mag_word, which
/// counts a reserved code as non-zero.
pub fn decode_lenient(words: &[u32], trits: usize) -> TernaryVec {
    let blocks = (trits + LANES_PER_PLANE - 1) / LANES_PER_PLANE;
    let mut planes = alloc::vec![BitPlane::default(); blocks];
    for (w, &word) in words.iter().enumerate() {
        let base = w * TRITS_PER_WORD;
        if base >= trits {
            break;
        }
        let (pos16, neg16, _reserved) = word_masks(word);
        let valid = valid_mask(trits - base);
        let block = base / LANES_PER_PLANE;
        if block >= blocks {
            break;
        }
        let shift = base % LANES_PER_PLANE;
        let window = 0xFFFFu64 << shift;
        let p = planes[block];
        let pos = (p.pos() & !window) | (((pos16 & valid) as u64) << shift);
        let neg = (p.neg() & !window) | (((neg16 & valid) as u64) << shift);
        if let Ok(np) = BitPlane::try_new(pos, neg) {
            planes[block] = np;
        }
    }
    TernaryVec::from_planes(planes, trits)
}

/// Encode bitplanes back into the published crate's 2-bit packed words.
///
/// Lanes at or beyond trits are written as code 00.
pub fn encode(planes: &[BitPlane], trits: usize) -> Vec<u32> {
    let words = (trits + TRITS_PER_WORD - 1) / TRITS_PER_WORD;
    let mut out = alloc::vec![0u32; words];
    for i in 0..trits {
        let block = i / LANES_PER_PLANE;
        let lane = (i % LANES_PER_PLANE) as u32;
        if block >= planes.len() {
            break;
        }
        let w = i / TRITS_PER_WORD;
        let j = (i % TRITS_PER_WORD) as u32;
        let code = match planes[block].lane(lane) {
            1 => 1u32,
            -1 => 2u32,
            _ => 0u32,
        };
        out[w] |= code << (2 * j);
    }
    out
}

/// Convenience: build a ternary vector directly from per-lane weights.
pub fn from_weights(weights: &[i8]) -> Result<TernaryVec, PlaneError> {
    let mut v = TernaryVec::with_trits(weights.len());
    for (i, &w) in weights.iter().enumerate() {
        v.set_lane(i, w)?;
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_masks(word: u32) -> (u16, u16, u16) {
        let (mut pos, mut neg, mut res) = (0u16, 0u16, 0u16);
        for j in 0..TRITS_PER_WORD {
            match trit_code(word, j as u32) {
                1 => pos |= 1u16 << j,
                2 => neg |= 1u16 << j,
                3 => res |= 1u16 << j,
                _ => {}
            }
        }
        (pos, neg, res)
    }

    #[test]
    fn swar_word_masks_match_the_naive_reading() {
        let mut x = 0x1234_5678u32;
        for _ in 0..10_000 {
            x = x.wrapping_mul(0x2545_F491) ^ (x >> 17);
            assert_eq!(word_masks(x), naive_masks(x), "word {x:#010x}");
        }
        for w in [0u32, 0xFFFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x0000_0003] {
            assert_eq!(word_masks(w), naive_masks(w), "word {w:#010x}");
        }
    }

    #[test]
    fn strict_decode_reports_the_first_reserved_trit() {
        let word = 0b11u32 | (1u32 << 4);
        match decode(&[word], 16) {
            Err(DecodeError::ReservedCode { word: w, trit }) => {
                assert_eq!(w, 0);
                assert_eq!(trit, 0);
            }
            other => panic!("expected a reserved-code error, got {other:?}"),
        }
    }
}
