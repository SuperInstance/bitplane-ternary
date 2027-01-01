//! Signed Q32.32 fixed point on two 32-bit limbs (no i128 / u128).
//!
//! This type mirrors the **published** `ternary-engine-q32` 0.1.0 semantics
//! bit for bit, because the parity harness has to compare like with like:
//!
//! * [`Q32::add_frac`] / [`Q32::sub_frac`] are 32-bit-limb carry / borrow
//!   operations that **wrap** on overflow. They are exactly the 64-bit
//!   `wrapping_add` / `wrapping_sub` of the zero-extended addend (the crate
//!   proves this too, and so does this crate's property test).
//! * [`Q32::mul`] rounds **half away from zero** and **wraps** (the top 32
//!   product bits are discarded).
//!
//! The library's own accumulation path does **not** use these wrapping ops:
//! see `crate::swar` for the checked, exact accumulator.

use core::cmp::Ordering;

/// Signed Q32.32 value stored as two 32-bit limbs.
///
/// `hi` is the signed high word (two's complement), `lo` the low word. The
/// numeric value is `bits / 2^32`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Q32 {
    /// Low 32 bits (fractional part plus low integer bits).
    pub lo: u32,
    /// High 32 bits (signed integer part, two's complement).
    pub hi: u32,
}

impl Q32 {
    /// Zero.
    pub const ZERO: Q32 = Q32 { lo: 0, hi: 0 };
    /// One.
    pub const ONE: Q32 = Q32 { lo: 0, hi: 1 };
    /// Minus one.
    pub const NEG_ONE: Q32 = Q32 {
        lo: 0,
        hi: 0xFFFF_FFFF,
    };
    /// One half.
    pub const HALF: Q32 = Q32 {
        lo: 0x8000_0000,
        hi: 0,
    };
    /// Smallest representable value, `-2^31`.
    pub const MIN: Q32 = Q32 {
        lo: 0,
        hi: 0x8000_0000,
    };
    /// Largest representable value, `2^31 - 2^-32`.
    pub const MAX: Q32 = Q32 {
        lo: 0xFFFF_FFFF,
        hi: 0x7FFF_FFFF,
    };

    /// Reinterpret a 64-bit two's-complement bit pattern.
    pub const fn from_bits(bits: u64) -> Q32 {
        Q32 {
            lo: bits as u32,
            hi: (bits >> 32) as u32,
        }
    }

    /// The 64-bit two's-complement bit pattern.
    pub const fn to_bits(self) -> u64 {
        ((self.hi as u64) << 32) | self.lo as u64
    }

    /// Build from an exact integer count of Q32.32 fractional units.
    ///
    /// `units` is the exact sum `sum_i w_i * x_i` carried out in units of
    /// `2^-32`; the bit pattern is that integer's two's-complement form, which
    /// is what the published crate's wrapping accumulator produces whenever
    /// no wrap occurred.
    pub const fn from_exact_units(units: i64) -> Q32 {
        Q32::from_bits(units as u64)
    }

    /// Construct from an i32 integer (exact; value == n).
    pub const fn from_i32(n: i32) -> Q32 {
        Q32 {
            lo: 0,
            hi: n as u32,
        }
    }

    /// Construct from a raw fractional word: value == frac / 2^32.
    pub const fn from_frac(frac: u32) -> Q32 {
        Q32 { lo: frac, hi: 0 }
    }

    /// Sign bit (true when negative).
    pub const fn is_negative(self) -> bool {
        (self.hi & 0x8000_0000) != 0
    }

    /// `self += f` where `f` is a non-negative 32-bit fractional addend.
    ///
    /// Explicit 32-bit carry; **wraps** (mirrors the published crate).
    #[inline]
    pub fn add_frac(&mut self, f: u32) {
        let lo = self.lo.wrapping_add(f);
        let carry = (lo < self.lo) as u32;
        self.lo = lo;
        self.hi = self.hi.wrapping_add(carry);
    }

    /// `self -= f` where `f` is a non-negative 32-bit fractional addend.
    ///
    /// Explicit 32-bit borrow; **wraps** (mirrors the published crate).
    #[inline]
    pub fn sub_frac(&mut self, f: u32) {
        let lo = self.lo;
        let borrow = (lo < f) as u32;
        self.lo = lo.wrapping_sub(f);
        self.hi = self.hi.wrapping_sub(borrow);
    }

    /// Limb-wise two's-complement add; **wrapping**.
    pub const fn wrapping_add(self, o: Q32) -> Q32 {
        let lo = self.lo.wrapping_add(o.lo);
        let carry = (lo < self.lo) as u32;
        Q32 {
            lo,
            hi: self.hi.wrapping_add(o.hi).wrapping_add(carry),
        }
    }

    /// Limb-wise two's-complement sub; **wrapping**.
    pub const fn wrapping_sub(self, o: Q32) -> Q32 {
        let lo = self.lo.wrapping_sub(o.lo);
        let borrow = (self.lo < o.lo) as u32;
        Q32 {
            lo,
            hi: self.hi.wrapping_sub(o.hi).wrapping_sub(borrow),
        }
    }

    /// Two's-complement negation; **wrapping** (MIN maps to itself).
    pub const fn wrapping_neg(self) -> Q32 {
        let nlo = (!self.lo).wrapping_add(1);
        let carry = (nlo == 0) as u32;
        Q32 {
            lo: nlo,
            hi: (!self.hi).wrapping_add(carry),
        }
    }

    /// Signed comparison (two's-complement).
    pub fn cmp_signed(&self, o: &Q32) -> Ordering {
        let a = self.hi as i32;
        let b = o.hi as i32;
        match a.cmp(&b) {
            Ordering::Equal => self.lo.cmp(&o.lo),
            other => other,
        }
    }

    /// The magnitude of the raw 64-bit bit pattern (`|bits as i64|`).
    fn magnitude(self) -> u64 {
        if self.is_negative() {
            (!self.to_bits()).wrapping_add(1)
        } else {
            self.to_bits()
        }
    }
}

impl PartialOrd for Q32 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(core::cmp::Ord::cmp(self, other))
    }
}

impl Ord for Q32 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_signed(other)
    }
}

/// Q32.32 x Q32.32 -> Q32.32: round half away from zero; **wrapping**
/// (the top 32 product bits are discarded). No 128-bit type is used.
impl core::ops::Mul for Q32 {
    type Output = Q32;

    fn mul(self, o: Q32) -> Q32 {
        let neg = self.is_negative() ^ o.is_negative();
        let (w0, w1, w2) = umul96(self.magnitude(), o.magnitude());
        let mut r_lo = w1;
        let mut r_hi = w2;
        if w0 >= 0x8000_0000 {
            // round half away from zero
            let lo = r_lo.wrapping_add(1);
            let carry = (lo < r_lo) as u32;
            r_lo = lo;
            r_hi = r_hi.wrapping_add(carry);
        }
        let mag = Q32 { lo: r_lo, hi: r_hi };
        if neg {
            mag.wrapping_neg()
        } else {
            mag
        }
    }
}

/// 64 x 64 -> 128 bit product, returned as the three 32-bit words
/// `(w0, w1, w2)` of the low 96 bits (least significant first).
///
/// The top 32 bits of the product are dropped, exactly as the published
/// crate's wrapping multiply does.
#[inline]
fn umul96(a: u64, b: u64) -> (u32, u32, u32) {
    let a0 = a & 0xFFFF_FFFF;
    let a1 = a >> 32;
    let b0 = b & 0xFFFF_FFFF;
    let b1 = b >> 32;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let carry0 = p00 >> 32;
    let t1 = (p01 & 0xFFFF_FFFF) + (p10 & 0xFFFF_FFFF) + carry0;
    let w1 = (t1 & 0xFFFF_FFFF) as u32;
    let carry1 = t1 >> 32;
    let t2 = (p01 >> 32) + (p10 >> 32) + (p11 & 0xFFFF_FFFF) + carry1;
    let w2 = (t2 & 0xFFFF_FFFF) as u32;
    let w3 = ((p11 >> 32) + (t2 >> 32)) as u32;
    let w0 = (p00 & 0xFFFF_FFFF) as u32;
    // w3 (the discarded top word) is computed for completeness only.
    let _ = w3;
    (w0, w1, w2)
}
