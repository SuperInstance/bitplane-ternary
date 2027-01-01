//! Dual-bitplane representation of a ternary vector.
//!
//! A ternary vector is `w in {-1, 0, +1}^K`. This module stores it as a
//! sequence of 64-lane blocks, each block holding two **disjoint** `u64` masks:
//!
//! * `pos` -- the lane is `+1`
//! * `neg` -- the lane is `-1`
//!
//! A lane with neither bit set is `0`. Because the masks are disjoint, the
//! three trit states are distinguishable and the weight of a block is exactly
//! `popcount(pos) - popcount(neg)`.

use alloc::vec::Vec;

/// Number of ternary lanes held by one bitplane word.
pub const LANES_PER_PLANE: usize = 64;

/// Why a bitplane could not be constructed.
///
/// This is a *typed* refusal, not a panic: the disjointness rule of the
/// representation is part of the type's contract, and the only way to break it
/// is to call the constructor, which says no.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneError {
    /// The `pos` and `neg` masks share at least one lane: a lane cannot be
    /// both `+1` and `-1`.
    Overlap {
        /// The requested `pos` mask.
        pos: u64,
        /// The requested `neg` mask.
        neg: u64,
    },
    /// A lane index or weight was outside the accepted domain.
    BadLane {
        /// The offending lane index.
        index: usize,
        /// The offending weight.
        weight: i8,
    },
}

/// One 64-lane dual bitplane.
///
/// The disjointness invariant (`pos & neg == 0`) is **established at
/// construction and enforced by the type**: both masks are private, there is no
/// setter that can create an overlap, and the constructors reject overlapping
/// input. Nothing at a use site has to re-check it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct BitPlane {
    pos: u64,
    neg: u64,
}

impl BitPlane {
    /// Build a bitplane from two masks, or `None` if they overlap.
    ///
    /// Const-friendly: the disjointness check is a single `and`.
    pub const fn new(pos: u64, neg: u64) -> Option<Self> {
        if pos & neg != 0 {
            None
        } else {
            Some(BitPlane { pos, neg })
        }
    }

    /// Build a bitplane from two masks, or a typed error if they overlap.
    pub fn try_new(pos: u64, neg: u64) -> Result<Self, PlaneError> {
        match BitPlane::new(pos, neg) {
            Some(p) => Ok(p),
            None => Err(PlaneError::Overlap { pos, neg }),
        }
    }

    /// Build a bitplane from a slice of per-lane weights (`-1`, `0`, `+1`).
    ///
    /// Returns `None` if the slice is longer than 64 lanes or holds a weight
    /// outside `{-1, 0, +1}`.
    pub fn from_weights(weights: &[i8]) -> Option<Self> {
        if weights.len() > LANES_PER_PLANE {
            return None;
        }
        let mut pos = 0u64;
        let mut neg = 0u64;
        for (i, &w) in weights.iter().enumerate() {
            match w {
                1 => pos |= 1u64 << i,
                -1 => neg |= 1u64 << i,
                0 => {}
                _ => return None,
            }
        }
        BitPlane::new(pos, neg)
    }

    /// The `+1` mask.
    pub const fn pos(self) -> u64 {
        self.pos
    }

    /// The `-1` mask.
    pub const fn neg(self) -> u64 {
        self.neg
    }

    /// The mask of lanes that are not zero.
    pub const fn nonzero(self) -> u64 {
        self.pos | self.neg
    }

    /// The weight of lane `i`: `+1`, `-1` or `0`.
    pub const fn lane(self, i: u32) -> i8 {
        let bit = 1u64 << (i & 63);
        if self.pos & bit != 0 {
            1
        } else if self.neg & bit != 0 {
            -1
        } else {
            0
        }
    }

    /// The exact sum of the lane weights (in `{-1,0,+1}`).
    pub fn weight_sum(self) -> i64 {
        self.pos.count_ones() as i64 - self.neg.count_ones() as i64
    }

    /// The number of non-zero lanes.
    pub fn nonzero_count(self) -> u64 {
        self.nonzero().count_ones() as u64
    }

    /// True when no lane carries a weight.
    pub fn is_zero(self) -> bool {
        self.nonzero() == 0
    }
}

/// A ternary vector held as dual bitplanes.
///
/// The vector has `trits` meaningful lanes; lanes at or beyond `trits` are
/// structurally zero and are never read by the kernels.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct TernaryVec {
    planes: Vec<BitPlane>,
    trits: usize,
}

impl TernaryVec {
    /// An all-zero ternary vector of `trits` lanes.
    pub fn with_trits(trits: usize) -> Self {
        let blocks = (trits + LANES_PER_PLANE - 1) / LANES_PER_PLANE;
        TernaryVec {
            planes: alloc::vec![BitPlane::default(); blocks],
            trits,
        }
    }

    /// Wrap existing planes, declaring how many of their lanes are meaningful.
    ///
    /// The caller owns the disjointness of the planes it passes in (they can
    /// only have come from `BitPlane::new` / `BitPlane::try_new` /
    /// `BitPlane::from_weights`, all of which guarantee it).
    pub fn from_planes(planes: Vec<BitPlane>, trits: usize) -> Self {
        let blocks = (trits + LANES_PER_PLANE - 1) / LANES_PER_PLANE;
        debug_assert!(planes.len() >= blocks);
        TernaryVec { planes, trits }
    }

    /// Number of meaningful lanes.
    pub fn trits(&self) -> usize {
        self.trits
    }

    /// The bitplane blocks.
    pub fn planes(&self) -> &[BitPlane] {
        &self.planes
    }

    /// The bitplane blocks, mutably.
    pub fn planes_mut(&mut self) -> &mut [BitPlane] {
        &mut self.planes
    }

    /// The weight of lane `i` (`+1`, `-1`, `0`).
    pub fn lane(&self, i: usize) -> i8 {
        if i >= self.trits {
            return 0;
        }
        self.planes[i / LANES_PER_PLANE].lane((i % LANES_PER_PLANE) as u32)
    }

    /// Set the weight of lane `i`.
    ///
    /// Both mask bits of the lane are cleared before one is set, so the
    /// disjointness invariant survives every mutation by construction.
    pub fn set_lane(&mut self, i: usize, weight: i8) -> Result<(), PlaneError> {
        if i >= self.trits {
            return Err(PlaneError::BadLane { index: i, weight });
        }
        if !matches!(weight, -1..=1) {
            return Err(PlaneError::BadLane { index: i, weight });
        }
        let block = i / LANES_PER_PLANE;
        let lane = (i % LANES_PER_PLANE) as u32;
        let bit = 1u64 << lane;
        let p = self.planes[block];
        let pos = (p.pos() & !bit) | if weight == 1 { bit } else { 0 };
        let neg = (p.neg() & !bit) | if weight == -1 { bit } else { 0 };
        self.planes[block] = BitPlane::try_new(pos, neg)?;
        Ok(())
    }

    /// The number of non-zero lanes.
    pub fn nonzero_count(&self) -> u64 {
        let mut n = 0u64;
        for (b, p) in self.planes.iter().enumerate() {
            let base = b * LANES_PER_PLANE;
            if base >= self.trits {
                break;
            }
            let lanes_in_block = core::cmp::min(LANES_PER_PLANE, self.trits - base);
            let mask = if lanes_in_block == LANES_PER_PLANE {
                u64::MAX
            } else {
                (1u64 << lanes_in_block) - 1
            };
            n += (p.nonzero() & mask).count_ones() as u64;
        }
        n
    }
}
