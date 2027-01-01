//! Shared deterministic RNG for the parity harness.
//!
//! The generator is the same xorshift64 the published crate's own test suite
//! uses, so a case index means the same thing in both trees. Every seed used
//! in this crate is listed in `seeds.json`.

#![allow(dead_code)]

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Number of random trit codes in a packed word, drawn uniformly from the
/// three *valid* codes (00, 01, 10). The reserved code 11 is exercised
/// separately, because it is not a trit.
pub fn random_valid_word(rng: &mut Rng) -> u32 {
    let mut w = 0u32;
    for j in 0..16u32 {
        let code = match rng.next_u32() % 3 {
            0 => 0u32,
            1 => 1,
            _ => 2,
        };
        w |= code << (2 * j);
    }
    w
}
