//! # bitplane-ternary
//!
//! A dual-bitplane SWAR ternary kernel that is **bit-identical** to the published
//! `ternary-engine-q32` 0.2.0 matvec / projection reductions, on the same
//! `#![no_std]` + `#![forbid(unsafe_code)]` + zero-runtime-dependency terms.
//! The 0.1.0 oracle stays as a regression fixture.
//!
//! ## What the representation is
//!
//! A ternary vector `w in {-1, 0, +1}^K` is stored as **two disjoint 64-bit
//! masks per 64 lanes**:
//!
//! * `pos` — lane `i` is `+1`
//! * `neg` — lane `i` is `-1`
//!
//! so a lane is `+1`, `-1` or `0` by inspection of two bits, and the weight of
//! the whole vector is `popcount(pos) - popcount(neg)`. Two disjoint masks give
//! three states per lane, which is exactly the three states a trit has — the
//! encoding is total on trits and rejects the published crate's *reserved*
//! 2-bit code `11` rather than guessing what it meant.
//!
//! ## The invariant is typed, not asserted
//!
//! `BitPlane` keeps its masks **private**. The only way to build one is
//! `BitPlane::new` / `BitPlane::try_new`, which refuse overlapping masks, and
//! the only mutator (`TernaryVec::set_lane`) clears both bits before setting
//! one. There is no `assert!` standing in for the rule at a use site: after
//! construction, `pos & neg == 0` holds because the type cannot be built any
//! other way.
//!
//! ## The signed-popcount identity
//!
//! For a 0/1 selector mask `x` over the same 64 lanes:
//!
//! ```text
//! sum_i w_i * x_i  =  popcount(pos & x) - popcount(neg & x)
//! ```
//!
//! because the sum only sees lanes where `x` is set, and on those lanes the
//! trit is `+1`, `-1` or `0`. Equivalently, with `nz = popcount((pos|neg) & x)`,
//!
//! ```text
//! sum_i w_i * x_i  =  2 * popcount(pos & x) - nz
//! ```
//!
//! which is the same identity shape the z3-sm89 ternary GEMM uses
//! (`a . w = 2 * agree - nz`). This is a whole 64-lane integer dot product in
//! four instructions — the shape the crate's scalar loop cannot reach.
//!
//! ## Exactness policy
//!
//! * The **accumulator path** (`swar::matvec_exact`, `swar::project_exact`) is
//!   **checked and exact**: the sum is carried in a signed 64-bit integer of
//!   Q32.32 fractional units, every step is `checked_add` / `checked_sub`, and
//!   an out-of-range total returns the typed `AccumError::Overflow` instead of
//!   wrapping silently.
//! * The **Q32 scalar ops** (`q32::Q32::add_frac`, `sub_frac`, `mul`) mirror
//!   the published crate's *wrapping* semantics bit-for-bit. That is deliberate:
//!   they exist so the parity harness can compare like with like. The library's
//!   own accumulate path never uses them.
//!
//! ## What is certified vs measured
//!
//! * **Certified** (in-crate property tests): the bit-identical equality of the
//!   bitplane path and the published crate's path on the crate's own test data,
//!   the `mod 2^64` accumulator lemma, the order-independence property, and the
//!   reserved-code semantics.
//! * **Measured** (see `RESULTS.md`): matvec throughput vs the published scalar
//!   path, and the bytes-per-vector comparison.
//! * **[design]**: the GPU legs (Tensor Core byte-slicing, warp `__ballot`
//!   reductions) are *not* built here. This crate is the CPU/no_std portable lane
//!   only.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod encode;
pub mod plane;
pub mod q32;
pub mod swar;

pub use encode::{decode, decode_lenient, encode, DecodeError, TRITS_PER_WORD};
pub use plane::{BitPlane, PlaneError, TernaryVec, LANES_PER_PLANE};
pub use q32::Q32;
pub use swar::{
    masked_dot, masked_nonzero, matvec_alpha_exact, matvec_exact, project_exact, AccumError,
    Projection,
};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
