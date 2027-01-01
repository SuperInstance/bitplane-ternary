//! SWAR kernels over the dual bitplanes.
//!
//! # The signed-popcount identity
//!
//! Let `w in {-1, 0, +1}^64` be a bitplane and `x` a 0/1 selector mask over
//! the same lanes. Then
//!
//! ```text
//! sum_i w_i * x_i  =  popcount(pos & x) - popcount(neg & x)
//! ```
//!
//! The sum only sees lanes where `x` is set; on such a lane the trit is
//! `+1`, `-1` or `0`, and the two popcounts are exactly the counts of the
//! first two cases. Writing `nz = popcount((pos | neg) & x)` for the number of
//! selected non-zero lanes, the same quantity is
//!
//! ```text
//! sum_i w_i * x_i  =  2 * popcount(pos & x) - nz
//! ```
//!
//! -- the same shape as the z3-sm89 ternary GEMM identity
//! (`a . w = 2 * agree - nz`). Either way a 64-lane integer dot product
//! costs four instructions and one popcount, with no per-lane branch.
//!
//! # The exact accumulator
//!
//! The Q32.32 kernels below do **not** use the wrapping accumulator of the
//! published crate. They carry the sum in a signed 64-bit integer of Q32.32
//! fractional units, and every step is `checked_add` / `checked_sub`. A total
//! that leaves the i64 range returns [`AccumError::Overflow`] instead of
//! wrapping silently.
//!
//! Because integer addition is associative and commutative, the *value* of the
//! sum does not depend on the order the terms are accumulated in. That is the
//! order-independence property this crate verifies by brute force
//! (`tests/props.rs`); it is what lets the checked path and the published
//! crate's wrapping path agree bit for bit in the no-wrap regime.

use crate::plane::{BitPlane, LANES_PER_PLANE};
use crate::q32::Q32;

/// Chirp constant for the primary projection (golden-ratio), as in the
/// published crate.
pub const C: u32 = 0x9E37_79B9;
/// Independent second chirp constant, as in the published crate.
pub const C2: u32 = 0x85EB_CA6B;

/// Why an exact accumulation could not be completed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccumError {
    /// The exact sum left the signed 64-bit range.
    ///
    /// The published crate would have wrapped here. This crate refuses to.
    Overflow {
        /// Number of lanes that were summed.
        terms: usize,
    },
}

/// The two projections plus the non-zero-weight count of a ternary vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Projection {
    /// Exact sum of the `+1`-weighted chirp values, in Q32.32 fractional units.
    pub dot: i64,
    /// Exact sum of the `-1`-weighted second-chirp values, in Q32.32 units.
    pub dot2: i64,
    /// Number of non-zero trits.
    pub mag: u64,
}

/// The signed-popcount masked dot product of one 64-lane block.
///
/// `sum_i w_i * x_i` for `x_i in {0, 1}`, in four instructions.
#[inline]
pub fn masked_dot(plane: &BitPlane, mask: u64) -> i64 {
    let plus = (plane.pos() & mask).count_ones() as i64;
    let minus = (plane.neg() & mask).count_ones() as i64;
    plus - minus
}

/// The number of selected non-zero lanes in one block.
#[inline]
pub fn masked_nonzero(plane: &BitPlane, mask: u64) -> u64 {
    (plane.nonzero() & mask).count_ones() as u64
}

/// The signed-popcount masked dot product over a whole vector.
pub fn masked_dot_vec(planes: &[BitPlane], mask: u64) -> i64 {
    let mut acc = 0i64;
    for p in planes {
        acc += masked_dot(p, mask);
    }
    acc
}

/// One checked accumulation step: the running total plus a signed delta.
///
/// This is the only place the exact accumulator can fail, and it fails
/// *typed*: the caller gets an AccumError::Overflow instead of a wrapped
/// value.
#[inline]
fn checked_acc(acc: &mut i64, delta: i64, terms: usize) -> Result<(), AccumError> {
    *acc = acc
        .checked_add(delta)
        .ok_or(AccumError::Overflow { terms })?;
    Ok(())
}

/// Exact Q32.32 ternary matvec: `sum_i w_i * x_i`, in Q32.32 fractional units.
///
/// `trits` is the number of meaningful lanes; `xs` holds the Q0.32 inputs.
/// Exactly as in the published crate, only the first `min(trits, xs.len())`
/// lanes contribute: a shorter `xs` truncates the sum, a longer one is
/// ignored.
///
/// This is the **skip-zero** SWAR kernel: it walks the set bits of the `pos`
/// and `neg` masks, so a lane with weight 0 costs nothing beyond the two
/// mask words it lives in.
pub fn matvec_exact(planes: &[BitPlane], trits: usize, xs: &[u32]) -> Result<i64, AccumError> {
    let terms = core::cmp::min(trits, xs.len());
    let mut acc: i64 = 0;
    let mut i = 0usize;
    while i < terms {
        let block = i / LANES_PER_PLANE;
        if block >= planes.len() {
            break;
        }
        let base = block * LANES_PER_PLANE;
        let end = core::cmp::min(base + LANES_PER_PLANE, terms);
        let lanes = end - base;
        let valid = if lanes == LANES_PER_PLANE {
            u64::MAX
        } else {
            (1u64 << lanes) - 1
        };
        let p = planes[block];
        let mut m = p.pos() & valid;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            checked_acc(&mut acc, xs[base + j] as i64, terms)?;
            m &= m - 1;
        }
        let mut m = p.neg() & valid;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            checked_acc(&mut acc, -(xs[base + j] as i64), terms)?;
            m &= m - 1;
        }
        i = end;
    }
    Ok(acc)
}

/// Exact Q32.32 matvec, one lane at a time, **branchless**.
///
/// The lane weight is applied as a signed multiply (`* -1` / `* 0` / `* 1`),
/// so there is no data-dependent branch on the trit. This is the control
/// kernel for the skip-zero one: same arithmetic, different instruction mix.
pub fn matvec_exact_lane(planes: &[BitPlane], trits: usize, xs: &[u32]) -> Result<i64, AccumError> {
    let terms = core::cmp::min(trits, xs.len());
    let mut acc: i64 = 0;
    for (i, &x) in xs.iter().take(terms).enumerate() {
        let block = i / LANES_PER_PLANE;
        if block >= planes.len() {
            break;
        }
        let lane = (i % LANES_PER_PLANE) as u32;
        let w = planes[block].lane(lane) as i64;
        acc = acc
            .checked_add(w * x as i64)
            .ok_or(AccumError::Overflow { terms })?;
    }
    Ok(acc)
}

/// Exact Q32.32 matvec scaled by a shared Q32.32 factor.
///
/// The scale is applied with the published crate's `Q32::mul` semantics
/// (round half away from zero, wrapping), so the result is bit-identical to
/// the crate's `matvec_alpha` whenever the accumulation did not overflow.
pub fn matvec_alpha_exact(
    planes: &[BitPlane],
    trits: usize,
    xs: &[u32],
    alpha: Q32,
) -> Result<Q32, AccumError> {
    let acc = matvec_exact(planes, trits, xs)?;
    Ok(Q32::from_exact_units(acc) * alpha)
}

/// Exact projection of a ternary vector: the two chirp-weighted dot products
/// plus the non-zero count.
///
/// The chirp value of lane `i` is `(i + t).wrapping_mul(c)`, which is the
/// published crate's `(word * 16 + t + trit).wrapping_mul(c)` -- the same
/// number, because the global lane index is `word * 16 + trit`.
pub fn project_exact(planes: &[BitPlane], trits: usize, t: u32) -> Result<Projection, AccumError> {
    let mut dot: i64 = 0;
    let mut dot2: i64 = 0;
    let mut mag: u64 = 0;
    let mut i = 0usize;
    while i < trits {
        let block = i / LANES_PER_PLANE;
        if block >= planes.len() {
            break;
        }
        let base = block * LANES_PER_PLANE;
        let end = core::cmp::min(base + LANES_PER_PLANE, trits);
        let lanes = end - base;
        let valid = if lanes == LANES_PER_PLANE {
            u64::MAX
        } else {
            (1u64 << lanes) - 1
        };
        let p = planes[block];
        let mut m = p.pos() & valid;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            let idx = (base + j) as u32;
            let x = idx.wrapping_add(t).wrapping_mul(C) as i64;
            let x2 = idx.wrapping_add(t).wrapping_mul(C2) as i64;
            checked_acc(&mut dot, x, trits)?;
            checked_acc(&mut dot2, x2, trits)?;
            m &= m - 1;
        }
        let mut m = p.neg() & valid;
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            let idx = (base + j) as u32;
            let x = idx.wrapping_add(t).wrapping_mul(C) as i64;
            let x2 = idx.wrapping_add(t).wrapping_mul(C2) as i64;
            checked_acc(&mut dot, -x, trits)?;
            checked_acc(&mut dot2, -x2, trits)?;
            m &= m - 1;
        }
        mag += (p.nonzero() & valid).count_ones() as u64;
        i = end;
    }
    Ok(Projection { dot, dot2, mag })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exact_accumulator_refuses_to_wrap() {
        // The typed overflow path, exercised directly: this is the same
        // checked step the kernels use.
        let mut acc = i64::MAX;
        assert_eq!(
            checked_acc(&mut acc, 1, 2),
            Err(AccumError::Overflow { terms: 2 })
        );
        assert_eq!(acc, i64::MAX, "the total is left untouched on overflow");
        let mut acc = i64::MIN;
        assert_eq!(
            checked_acc(&mut acc, -1, 2),
            Err(AccumError::Overflow { terms: 2 })
        );
        // and a step that fits is applied exactly
        let mut acc = 0i64;
        checked_acc(&mut acc, -5, 2).unwrap();
        checked_acc(&mut acc, 7, 2).unwrap();
        assert_eq!(acc, 2);
    }

    #[test]
    fn masked_dot_matches_the_documented_identity() {
        let plane = BitPlane::from_weights(&[1i8, -1, 0, 1]).unwrap();
        assert_eq!(masked_dot(&plane, 0b1111), 1); // +1 -1 +0 +1 = 1
        assert_eq!(masked_dot(&plane, 0b0001), 1);
        assert_eq!(masked_dot(&plane, 0b0010), -1);
        assert_eq!(masked_dot(&plane, 0b0011), 0);
        assert_eq!(masked_nonzero(&plane, 0b1111), 3);
    }
}
