//! Matvec throughput: dual-bitplane kernels vs the published scalar Q32 path.
//!
//! Method (stated, so the numbers can be argued with):
//!
//! * std::time::Instant, single thread, release build.
//! * Each measurement is REPS = 5 timed reps of ITERS matvec calls; the
//!   reported number is the **minimum** rep (best case, least noise).
//! * ITERS is scaled so a rep takes at least MIN_REP_NS nanoseconds.
//! * The same words and the same inputs are used by every path.
//! * The bitplane paths are measured on **already decoded** planes; the decode
//!   cost is measured separately, because a fair end-to-end number has to
//!   include it.
//!
//! Run: cargo run --release --example bench_matvec

use std::time::Instant;

use bitplane_ternary::encode::{decode, decode_into};
use bitplane_ternary::swar::{matvec_exact, matvec_exact_lane};

use ternary_engine::hash::splitmix32;
use ternary_engine::ternary::{matvec as crate_matvec, tile_word, TRITS_PER_WORD};

const REPS: usize = 5;
const MIN_REP_NS: u128 = 120_000_000; // 120 ms per timed rep

fn bench<F: FnMut() -> u64>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let t0 = Instant::now();
        let mut sink = 0u64;
        for _ in 0..iters {
            sink ^= f();
        }
        let dt = t0.elapsed().as_nanos() as f64;
        std::hint::black_box(sink);
        best = best.min(dt / iters as f64);
    }
    best
}

fn main() {
    println!("# bitplane-ternary matvec throughput");
    println!("# widths in trits; ns per matvec; ratio = published_ns / bitplane_ns (>1 = bitplane faster)");
    println!();
    println!("| trits | published_ns | bitplane_ns | lane_ns | ratio_sw | ratio_lane | decode_ns | e2e_ns | ratio_e2e | packed_B | bitplane_B | dense_f32_B |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");

    for &trits in &[32usize, 64, 256, 1024] {
        let nwords = trits / TRITS_PER_WORD as usize;
        let words: Vec<u32> = (0..nwords)
            .map(|w| tile_word((w as u32) * TRITS_PER_WORD, 0xDE04))
            .collect();
        let xs: Vec<u32> = (0..trits).map(|i| splitmix32(0xE000 + i as u32)).collect();
        let planes = decode(&words, trits).expect("no reserved code in tile words");
        let pp = planes.planes().to_vec();

        // calibrate: measure one call, then scale the iteration count so a
        // timed rep takes at least MIN_REP_NS nanoseconds.
        let t0 = Instant::now();
        let mut probe = 0u64;
        for _ in 0..1_000 {
            probe ^= crate_matvec(&words, &xs).to_bits();
        }
        std::hint::black_box(probe);
        let per_call = (t0.elapsed().as_nanos() as f64 / 1_000.0).max(1.0);
        let iters = ((MIN_REP_NS as f64 / per_call) as usize).clamp(1_000, 5_000_000);

        let published_ns = bench(iters, || crate_matvec(&words, &xs).to_bits());
        let bitplane_ns = bench(iters, || matvec_exact(&pp, trits, &xs).unwrap() as u64);
        let lane_ns = bench(iters, || matvec_exact_lane(&pp, trits, &xs).unwrap() as u64);
        let decode_ns = bench(iters.min(20_000), || {
            decode(&words, trits).map(|v| v.trits() as u64).unwrap_or(0)
        });
        // one-shot path: decode the weights (into a reused buffer) and
        // immediately use them
        let mut buf: Vec<bitplane_ternary::plane::BitPlane> = Vec::new();
        let e2e_ns = bench(iters.min(20_000), || {
            decode_into(&mut buf, &words, trits).unwrap();
            matvec_exact(&buf, trits, &xs).unwrap() as u64
        });

        let packed_bytes = nwords * 4;
        let bitplane_bytes = pp.len() * 16;
        let dense_bytes = trits * 4;

        println!(
            "| {trits} | {published_ns:.1} | {bitplane_ns:.1} | {lane_ns:.1} | {:.3} | {:.3} | {decode_ns:.1} | {e2e_ns:.1} | {:.3} | {packed_bytes} | {bitplane_bytes} | {dense_bytes} |",
            published_ns / bitplane_ns,
            published_ns / lane_ns,
            published_ns / e2e_ns
        );
    }

    println!();
    println!("# memory: both representations store 2 bits per trit (0.25 B/trit);");
    println!("# a dense f32 / Q32.32 activation vector costs 4 B per trit, i.e. 16x more.");
    println!("# the information-theoretic floor for a trit is log2(3) = 1.585 bits, so the");
    println!("# 2-bit encodings (published packed words AND this dual bitplane) sit 26%");
    println!("# above that floor -- the dual bitplane buys access pattern, not density.");
}
