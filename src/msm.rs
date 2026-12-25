//! Variable-base multi-scalar multiplication, in core and out of core.
//!
//! The MSM is the universal heavy primitive under every SNARK (KZG commit,
//! Groth16, PLONK/Halo2, folding), and the bases are the prover's biggest memory
//! consumer: the SRS / proving key is `O(n)` curve points, gigabytes at scale.
//! So the out-of-core lever is to keep the bases on disk and stream them once.
//!
//! ## Why Pippenger is naturally out-of-core
//!
//! Pippenger's bucket method splits each scalar into `W = ceil(bits / c)` windows
//! of `c` bits. For window `j`, base `P_i` lands in bucket `digit(s_i, j)`; the
//! window sum is `Sum_d d * bucket[d]` (a running-sum reduction, no scalar muls),
//! and the windows recombine with `c` doublings between them.
//!
//! The key observation for streaming: a base's digits for *all* windows are known
//! from its scalar alone. So if we hold every window's buckets resident at once,
//! we touch each base exactly once and route it into all `W` buckets in a single
//! sequential pass. The bucket memory is `W * 2^(c-1)` points (digits are signed, and
//! negating a point is free), which is independent of `n` (~50 MB at `c = 16`), while the bases, the `O(n)` part, never need to
//! be resident beyond the current block. One sequential read of a multi-GB base
//! file, fixed RAM. (Group addition is abelian, so streaming order does not change
//! the result: the out-of-core point is bit-identical to the in-core one.)

use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use ark_bn254::{Fr, G1Affine, G1Projective};
use ark_ec::{AdditiveGroup, AffineRepr, VariableBaseMSM};
use ark_ff::PrimeField;
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress};
use ark_std::Zero;
use rayon::prelude::*;

/// In-core reference MSM (delegates to arkworks). The oracle every other path is
/// checked against, point for point.
pub fn msm_incore(bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    G1Projective::msm(bases, scalars).expect("bases and scalars must be the same length")
}

/// Window width heuristic: `c ~ ln(n)` bits, the classic Pippenger choice, with a
/// floor for tiny inputs and a ceiling that keeps the bucket array small.
fn window_bits(n: usize) -> usize {
    if n < 4 {
        2
    } else {
        ((n as f64).ln().ceil() as usize).clamp(4, 16)
    }
}

/// Threads to use for the per-block bucket fill. The fill is a scatter into the
/// shared bucket array, so it is bound by memory bandwidth, not cores: measured
/// at `n = 2^22` it speeds up to ~3-8 threads (~2.1 s, ~2x over one thread) and
/// then *regresses* as more threads contend for bandwidth (16 threads is slower
/// than 4). So we cap well below a high core count; the `min` with the core count
/// keeps it sane on small machines.
fn fill_threads() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |p| p.get());
    cores.clamp(1, 8)
}

/// Recode a little-endian `limbs` scalar into `out.len()` signed base-`2^c` digits,
/// each in `-(2^(c-1) - 1) ..= 2^(c-1)`, with `scalar = Sum_w out[w] * 2^(c*w)`.
///
/// A window above `2^(c-1)` borrows `2^c` from the next one. The caller sizes
/// `out` so its windows cover at least one bit more than the scalar has: the top
/// window plus carry is then at most `2^(c-1)`, so the last carry is always zero.
fn signed_digits(limbs: &[u64], c: usize, out: &mut [i32]) {
    let mask = (1u64 << c) - 1;
    let half = 1i32 << (c - 1);
    let mut carry = 0i32;
    for (w, digit) in out.iter_mut().enumerate() {
        let (limb, shift) = (w * c / 64, w * c % 64);
        let mut raw = limbs.get(limb).map_or(0, |l| l >> shift);
        if shift + c > 64 {
            raw |= limbs.get(limb + 1).map_or(0, |l| l << (64 - shift));
        }
        let d = (raw & mask) as i32 + carry;
        carry = i32::from(d > half);
        *digit = d - (carry << c);
    }
    debug_assert_eq!(carry, 0, "windows do not cover the scalar");
}

/// Every window's Pippenger buckets, the only state an MSM keeps between blocks.
///
/// Digits are signed: negating a curve point is free, so a base with digit `-d`
/// is subtracted from bucket `d` and only `2^(c-1)` buckets per window are needed
/// instead of `2^c - 1`. That halves the resident set and the final reduction.
struct Buckets {
    c: usize,
    windows: usize,
    /// `points[w * 2^(c-1) + d - 1]` is window `w`'s bucket for `|digit| = d`.
    points: Vec<G1Projective>,
}

impl Buckets {
    fn new(n: usize) -> Self {
        let c = window_bits(n);
        // One spare bit for the signed recoding's carry (see `signed_digits`).
        let windows = (Fr::MODULUS_BIT_SIZE as usize + 1).div_ceil(c);
        Self {
            c,
            windows,
            points: vec![G1Projective::zero(); windows << (c - 1)],
        }
    }

    /// Route a block of bases into all windows. Window `w` owns a disjoint slice
    /// of the bucket array, so the parallel fill needs no locks, and each bucket
    /// is still filled in input order.
    fn absorb(&mut self, bases: &[G1Affine], scalars: &[Fr]) {
        let (c, windows) = (self.c, self.windows);
        let mut digits = vec![0i32; scalars.len() * windows];
        digits
            .par_chunks_mut(windows)
            .zip(scalars)
            .for_each(|(out, s)| signed_digits(s.into_bigint().as_ref(), c, out));

        self.points
            .par_chunks_mut(1 << (c - 1))
            .enumerate()
            .for_each(|(w, buckets)| {
                for (p, digits) in bases.iter().zip(digits.chunks_exact(windows)) {
                    let d = digits[w];
                    let slot = d.unsigned_abs() as usize;
                    match d.signum() {
                        1 => buckets[slot - 1] += p,
                        -1 => buckets[slot - 1] -= p,
                        _ => {}
                    }
                }
            });
    }

    /// Reduce each window to `Sum_d d * bucket[d]` (a running sum from the top, in
    /// parallel across windows) and recombine with `c` doublings between windows.
    fn finish(&self) -> G1Projective {
        let sums: Vec<G1Projective> = self
            .points
            .par_chunks(1 << (self.c - 1))
            .map(|buckets| {
                let mut running = G1Projective::zero();
                let mut sum = G1Projective::zero();
                for b in buckets.iter().rev() {
                    running += b;
                    sum += &running;
                }
                sum
            })
            .collect();
        sums.iter().rev().fold(G1Projective::zero(), |mut acc, s| {
            for _ in 0..self.c {
                acc.double_in_place();
            }
            acc + s
        })
    }
}

/// In-core bucketed Pippenger (M1): the out-of-core path's bucket structure with
/// the bases in RAM, so it can be checked against [`msm_incore`] before any
/// streaming is involved. Result is the same group element as the oracle.
pub fn msm_pippenger(bases: &[G1Affine], scalars: &[Fr]) -> G1Projective {
    assert_eq!(bases.len(), scalars.len());
    if bases.is_empty() {
        return G1Projective::zero();
    }
    let mut buckets = Buckets::new(bases.len());
    buckets.absorb(bases, scalars);
    buckets.finish()
}

fn ser_err(e: ark_serialize::SerializationError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e)
}

/// Write `points` to `path` as uncompressed `CanonicalSerialize` records — the
/// fixed-width layout `msm_ooc` streams back.
pub fn write_points(path: &Path, points: &[G1Affine]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for p in points {
        p.serialize_uncompressed(&mut w).map_err(ser_err)?;
    }
    w.flush()
}

/// Write `scalars` to `path` as uncompressed records.
pub fn write_scalars(path: &Path, scalars: &[Fr]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for s in scalars {
        s.serialize_uncompressed(&mut w).map_err(ser_err)?;
    }
    w.flush()
}

/// Open a record file, rejecting one too short for `n` records of `size` bytes up
/// front rather than after streaming most of it.
fn open_records(path: &Path, n: usize, size: usize) -> io::Result<File> {
    let f = File::open(path)?;
    let (have, need) = (f.metadata()?.len(), n as u128 * size as u128);
    if u128::from(have) < need {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "{}: {have} bytes, but {n} records need {need}",
                path.display()
            ),
        ));
    }
    Ok(f)
}

/// Out-of-core variable-base MSM.
///
/// Streams the `n` bases and scalars from disk in `block`-sized chunks while
/// holding every window's buckets resident (`W * 2^(c-1)` points, independent
/// of `n`). Each base is routed into all `W` windows' buckets as it passes, so
/// the files are read exactly once, sequentially; resident set is
/// `O(W * 2^c + block)`. Equal to [`msm_incore`] on the same inputs (group
/// addition is order-independent, so the streaming order does not change the
/// point).
///
/// Each block is decoded once and its buckets are filled in parallel across
/// windows, which own disjoint slices of the bucket array.
///
/// Fails with `InvalidInput` if `block` is zero, and with `UnexpectedEof` if either
/// file holds fewer than `n` records.
pub fn msm_ooc(
    bases_file: &Path,
    scalars_file: &Path,
    n: usize,
    block: usize,
) -> io::Result<G1Projective> {
    if block == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block must be at least 1",
        ));
    }
    if n == 0 {
        return Ok(G1Projective::zero());
    }
    let block = block.min(n);
    let base_sz = G1Affine::generator().serialized_size(Compress::No);
    let scal_sz = Fr::zero().serialized_size(Compress::No);
    let mut bf = open_records(bases_file, n, base_sz)?;
    let mut sf = open_records(scalars_file, n, scal_sz)?;
    let mut bbuf = vec![0u8; block * base_sz];
    let mut sbuf = vec![0u8; block * scal_sz];
    let mut buckets = Buckets::new(n);

    // A pool sized to the bandwidth sweet spot (see `fill_threads`), not the whole
    // machine, so the scatter does not oversubscribe memory bandwidth.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(fill_threads())
        .build()
        .map_err(io::Error::other)?;

    let mut done = 0;
    while done < n {
        let this = block.min(n - done);
        let (bbuf, sbuf) = (&mut bbuf[..this * base_sz], &mut sbuf[..this * scal_sz]);
        bf.read_exact(bbuf)?;
        sf.read_exact(sbuf)?;
        pool.install(|| -> io::Result<()> {
            let bases: Vec<G1Affine> = decode(bbuf, base_sz)?;
            let scalars: Vec<Fr> = decode(sbuf, scal_sz)?;
            buckets.absorb(&bases, &scalars);
            Ok(())
        })?;
        done += this;
    }
    Ok(pool.install(|| buckets.finish()))
}

/// Decode a buffer of `size`-byte uncompressed records in parallel. Unchecked: the
/// files are trusted local data, not re-validated for curve membership.
fn decode<T: CanonicalDeserialize + Send>(buf: &[u8], size: usize) -> io::Result<Vec<T>> {
    buf.par_chunks_exact(size)
        .map(|r| T::deserialize_uncompressed_unchecked(r).map_err(ser_err))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::Field;
    use ark_std::UniformRand;

    // M1 correctness: the bucketed Pippenger must equal the arkworks oracle.
    // (Internal correctness check only — the outward proof that it works is the
    // cgroup demo, not this test.)
    #[test]
    fn pippenger_matches_arkworks() {
        let mut rng = ark_std::test_rng();
        for &n in &[0usize, 1, 2, 3, 4, 8, 31, 100, 257] {
            let bases: Vec<G1Affine> = (0..n).map(|_| G1Affine::rand(&mut rng)).collect();
            let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            assert_eq!(
                msm_pippenger(&bases, &scalars),
                msm_incore(&bases, &scalars),
                "mismatch at n={n}"
            );
        }
    }

    // M2 correctness: streaming msm_ooc must equal the arkworks oracle. Small
    // `block` forces the chunk loop to wrap. (Internal check; the outward proof
    // is the cgroup demo, not this.)
    #[test]
    fn ooc_matches_arkworks() {
        let mut rng = ark_std::test_rng();
        let dir = std::env::temp_dir();
        for &n in &[1usize, 2, 8, 100, 257] {
            let bases: Vec<G1Affine> = (0..n).map(|_| G1Affine::rand(&mut rng)).collect();
            let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
            let bp = dir.join(format!("ss_msm_b_{}_{n}", std::process::id()));
            let sp = dir.join(format!("ss_msm_s_{}_{n}", std::process::id()));
            write_points(&bp, &bases).unwrap();
            write_scalars(&sp, &scalars).unwrap();
            let got = msm_ooc(&bp, &sp, n, 7).unwrap();
            assert_eq!(got, msm_incore(&bases, &scalars), "mismatch at n={n}");
            std::fs::remove_file(&bp).ok();
            std::fs::remove_file(&sp).ok();
        }
    }

    // Scalars at the edges of the signed recoding: zero, the largest field
    // element, and digits sitting on and around the 2^(c-1) borrow threshold.
    // Repeated and identity bases exercise the doubling and no-op additions.
    #[test]
    fn edge_scalars_match_arkworks() {
        let mut scalars = vec![Fr::from(0u64), Fr::from(1u64), -Fr::from(1u64)];
        for bit in (1..254).step_by(5) {
            let p = Fr::from(2u64).pow([bit]);
            scalars.extend([p, p - Fr::from(1u64), p + Fr::from(1u64), -p]);
        }
        let g = G1Affine::generator();
        for n in [1, 2, 3, 5, 40, scalars.len()] {
            for bases in [
                vec![g; n],
                (0..n)
                    .map(|i| if i % 3 == 0 { G1Affine::zero() } else { g })
                    .collect(),
            ] {
                let s = &scalars[scalars.len() - n..];
                assert_eq!(msm_pippenger(&bases, s), msm_incore(&bases, s), "n={n}");
                let s = &scalars[..n];
                assert_eq!(msm_pippenger(&bases, s), msm_incore(&bases, s), "n={n}");
            }
        }
    }

    // The recoding must reconstruct the scalar at every window width in use, with
    // digits inside the bucket range.
    #[test]
    fn signed_digits_reconstruct() {
        let mut rng = ark_std::test_rng();
        for c in 2..=16usize {
            let mut digits = vec![0i32; 255usize.div_ceil(c)];
            for s in [Fr::from(0u64), -Fr::from(1u64), Fr::rand(&mut rng)] {
                signed_digits(s.into_bigint().as_ref(), c, &mut digits);
                let half = 1i32 << (c - 1);
                assert!(digits.iter().all(|&d| -half < d && d <= half));
                let radix = Fr::from(1u64 << c);
                let back = digits
                    .iter()
                    .rev()
                    .fold(Fr::from(0u64), |acc, &d| acc * radix + Fr::from(d));
                assert_eq!(back, s, "c={c}");
            }
        }
    }

    #[test]
    fn ooc_rejects_bad_input() {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let bp = dir.join(format!("ss_msm_bad_b_{pid}"));
        let sp = dir.join(format!("ss_msm_bad_s_{pid}"));
        write_points(&bp, &[G1Affine::generator(); 4]).unwrap();
        write_scalars(&sp, &[Fr::from(1u64); 4]).unwrap();
        let kind = |n, block| msm_ooc(&bp, &sp, n, block).unwrap_err().kind();
        // block = 0 used to loop forever.
        assert_eq!(kind(4, 0), io::ErrorKind::InvalidInput);
        assert_eq!(kind(5, 2), io::ErrorKind::UnexpectedEof);
        // A block far larger than the input must not be allocated up front.
        assert!(msm_ooc(&bp, &sp, 4, 1 << 40).is_ok());
        std::fs::remove_file(&bp).ok();
        std::fs::remove_file(&sp).ok();
    }
}
