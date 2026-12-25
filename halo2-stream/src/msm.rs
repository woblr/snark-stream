//! Out-of-core variable-base MSM over a halo2curves curve.
//!
//! Same streaming Pippenger as the arkworks side, retyped for the curves halo2
//! uses and made generic over `C: CurveAffine + SerdeObject` so a patched
//! `ParamsKZG<E>` (generic over the pairing engine) can call it for any engine —
//! `bn256` today, `bls12381` for free. One difference in shape from the arkworks
//! version: here the **scalars stay in RAM** (halo2 hands the prover the
//! polynomial coefficients as `&[C::Scalar]`) and only the **bases** — the SRS,
//! the `O(n)` part that is gigabytes — stream from disk. Buckets for every window
//! are held resident (`W * 2^(c-1)` points, independent of `n`), each base
//! routed into all windows as it passes, so the base file is read once.
//!
//! The result is the same group element as halo2curves' own [`msm_best`] on the
//! same inputs (group addition is abelian, so streaming order is irrelevant).

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use halo2curves::group::ff::PrimeField;
use halo2curves::group::prime::PrimeCurveAffine;
use halo2curves::group::Group;
use halo2curves::msm::msm_best;
use halo2curves::serde::SerdeObject;
use halo2curves::CurveAffine;
use rayon::prelude::*;

/// Window width: the classic `c ~ ln(n)` Pippenger choice, floored for tiny
/// inputs and capped to keep the bucket array bounded.
fn window_bits(n: usize) -> usize {
    if n < 4 {
        2
    } else {
        ((n as f64).ln().ceil() as usize).clamp(4, 16)
    }
}

/// Threads for the bucket scatter — capped well below a high core count because
/// the scatter is memory-bandwidth bound (it peaks around a handful of threads;
/// see the arkworks-side measurement). `min` with the core count stays sane on
/// small machines.
fn fill_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |p| p.get())
        .clamp(1, 8)
}

/// Recode a little-endian `repr` into `out.len()` signed base-`2^c` digits, each in
/// `-(2^(c-1) - 1) ..= 2^(c-1)`, with `scalar = Sum_w out[w] * 2^(c*w)`.
///
/// A window above `2^(c-1)` borrows `2^c` from the next one. The caller sizes
/// `out` so its windows cover at least one bit more than the scalar has: the top
/// window plus carry is then at most `2^(c-1)`, so the last carry is always zero.
/// `c <= 16`, so a window spans at most three bytes.
fn signed_digits(repr: &[u8], c: usize, out: &mut [i32]) {
    let mask = (1u32 << c) - 1;
    let half = 1i32 << (c - 1);
    let mut carry = 0i32;
    for (w, digit) in out.iter_mut().enumerate() {
        let (byte, shift) = (w * c / 8, w * c % 8);
        let raw = (0..3).fold(0u32, |acc, i| {
            acc | u32::from(repr.get(byte + i).copied().unwrap_or(0)) << (8 * i)
        });
        let d = ((raw >> shift) & mask) as i32 + carry;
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
struct Buckets<C: CurveAffine> {
    c: usize,
    windows: usize,
    /// `points[w * 2^(c-1) + d - 1]` is window `w`'s bucket for `|digit| = d`.
    points: Vec<C::Curve>,
}

impl<C: CurveAffine> Buckets<C> {
    fn new(n: usize) -> Self {
        let c = window_bits(n);
        // One spare bit for the signed recoding's carry (see `signed_digits`).
        let windows = (C::Scalar::NUM_BITS as usize + 1).div_ceil(c);
        Self {
            c,
            windows,
            points: vec![C::Curve::identity(); windows << (c - 1)],
        }
    }

    /// Route a block of bases into all windows. Window `w` owns a disjoint slice
    /// of the bucket array, so the parallel fill needs no locks, and each bucket
    /// is still filled in input order.
    fn absorb(&mut self, bases: &[C], scalars: &[C::Scalar]) {
        let (c, windows) = (self.c, self.windows);
        let mut digits = vec![0i32; scalars.len() * windows];
        digits
            .par_chunks_mut(windows)
            .zip(scalars)
            .for_each(|(out, s)| signed_digits(s.to_repr().as_ref(), c, out));

        self.points
            .par_chunks_mut(1 << (c - 1))
            .enumerate()
            .for_each(|(w, buckets)| {
                for (p, digits) in bases.iter().zip(digits.chunks_exact(windows)) {
                    let d = digits[w];
                    let slot = d.unsigned_abs() as usize;
                    match d.signum() {
                        1 => buckets[slot - 1] += *p,
                        -1 => buckets[slot - 1] -= *p,
                        _ => {}
                    }
                }
            });
    }

    /// Reduce each window to `Sum_d d * bucket[d]` (a running sum from the top, in
    /// parallel across windows) and recombine with `c` doublings between windows.
    fn finish(&self) -> C::Curve {
        let sums: Vec<C::Curve> = self
            .points
            .par_chunks(1 << (self.c - 1))
            .map(|buckets| {
                let mut running = C::Curve::identity();
                let mut sum = C::Curve::identity();
                for b in buckets.iter().rev() {
                    running += b;
                    sum += running;
                }
                sum
            })
            .collect();
        sums.iter().rev().fold(C::Curve::identity(), |mut acc, s| {
            for _ in 0..self.c {
                acc = acc.double();
            }
            acc + s
        })
    }
}

/// In-core reference: halo2curves' own MSM. The oracle every streamed path is
/// checked against, point for point.
pub fn msm_incore<C: CurveAffine>(bases: &[C], scalars: &[C::Scalar]) -> C::Curve {
    msm_best(scalars, bases)
}

/// In-core bucketed Pippenger (the streaming structure with bases in RAM), kept
/// so the algorithm can be checked against [`msm_incore`] before any disk is
/// involved.
pub fn msm_pippenger<C: CurveAffine>(bases: &[C], scalars: &[C::Scalar]) -> C::Curve {
    assert_eq!(bases.len(), scalars.len());
    if bases.is_empty() {
        return C::Curve::identity();
    }
    let mut buckets = Buckets::<C>::new(bases.len());
    buckets.absorb(bases, scalars);
    buckets.finish()
}

/// Serialized record width for a base point of curve `C` (halo2curves raw
/// uncompressed layout).
fn base_size<C: SerdeObject + PrimeCurveAffine>() -> usize {
    C::generator().to_raw_bytes().len()
}

/// Write `bases` to `path` in halo2curves raw uncompressed layout — the
/// fixed-width records [`msm_ooc_bases`] streams back.
pub fn write_bases<C: SerdeObject>(path: &Path, bases: &[C]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for b in bases {
        b.write_raw(&mut w)?;
    }
    w.flush()
}

/// Read `n` bases back from a [`write_bases`] file into RAM. Used to build the
/// *stock* (in-RAM) params for the A/B prover comparison; the streaming prover
/// never calls this.
pub fn read_bases<C>(path: &Path, n: usize) -> io::Result<Vec<C>>
where
    C: SerdeObject + PrimeCurveAffine,
{
    let base_sz = base_size::<C>();
    let mut r = BufReader::new(File::open(path)?);
    let mut buf = vec![0u8; base_sz];
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        r.read_exact(&mut buf)?;
        out.push(C::from_raw_bytes_unchecked(&buf));
    }
    Ok(out)
}

/// Out-of-core variable-base MSM with the bases streamed from `bases_file` and
/// the scalars resident. Reads exactly the first `scalars.len()` base records,
/// sequentially, in `block`-sized chunks; resident set is `O(W * 2^c + block)`
/// beyond the caller's scalars, independent of the SRS size on disk. Equal to
/// [`msm_incore`].
///
/// Fails with `InvalidInput` if `block` is zero, and with `UnexpectedEof` if the
/// file holds fewer than `scalars.len()` bases.
pub fn msm_ooc_bases<C>(
    bases_file: &Path,
    scalars: &[C::Scalar],
    block: usize,
) -> io::Result<C::Curve>
where
    C: CurveAffine + SerdeObject,
{
    if block == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "block must be at least 1",
        ));
    }
    let n = scalars.len();
    if n == 0 {
        return Ok(C::Curve::identity());
    }
    let block = block.min(n);
    let base_sz = base_size::<C>();
    let mut bf = File::open(bases_file)?;
    let (have, need) = (bf.metadata()?.len(), n as u128 * base_sz as u128);
    if u128::from(have) < need {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "{}: {have} bytes, but {n} bases need {need}",
                bases_file.display()
            ),
        ));
    }
    let mut buf = vec![0u8; block * base_sz];
    let mut buckets = Buckets::<C>::new(n);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(fill_threads())
        .build()
        .map_err(io::Error::other)?;

    for scalars in scalars.chunks(block) {
        let buf = &mut buf[..scalars.len() * base_sz];
        bf.read_exact(buf)?;
        pool.install(|| {
            let bases: Vec<C> = buf
                .par_chunks_exact(base_sz)
                .map(C::from_raw_bytes_unchecked)
                .collect();
            buckets.absorb(&bases, scalars);
        });
    }
    Ok(pool.install(|| buckets.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2curves::bn256::{Fr, G1Affine, G1};
    use halo2curves::group::ff::Field;
    use halo2curves::group::Curve;

    fn sample(n: usize) -> (Vec<G1Affine>, Vec<Fr>) {
        // Deterministic-but-varied: bases = i*G, scalars = a small LCG. No rng dep.
        let g = G1::generator();
        let mut acc = g;
        let mut bases = Vec::with_capacity(n);
        let mut scalars = Vec::with_capacity(n);
        let mut x = Fr::from(7);
        for _ in 0..n {
            bases.push(acc.to_affine());
            acc += g;
            x = x * Fr::from(1103515245u64) + Fr::from(12345u64);
            scalars.push(x);
        }
        (bases, scalars)
    }

    #[test]
    fn pippenger_matches_msm_best() {
        for &n in &[0usize, 1, 2, 3, 4, 8, 31, 100, 257] {
            let (bases, scalars) = sample(n);
            assert_eq!(
                msm_pippenger::<G1Affine>(&bases, &scalars),
                msm_incore::<G1Affine>(&bases, &scalars),
                "mismatch at n={n}"
            );
        }
    }

    #[test]
    fn ooc_matches_msm_best() {
        let dir = std::env::temp_dir();
        for &n in &[1usize, 2, 8, 100, 257] {
            let (bases, scalars) = sample(n);
            let bp = dir.join(format!("hs_msm_b_{}_{n}", std::process::id()));
            write_bases(&bp, &bases).unwrap();
            // block=7 forces the chunk loop to wrap.
            let got = msm_ooc_bases::<G1Affine>(&bp, &scalars, 7).unwrap();
            assert_eq!(
                got,
                msm_incore::<G1Affine>(&bases, &scalars),
                "mismatch at n={n}"
            );
            std::fs::remove_file(&bp).ok();
        }
    }

    // Scalars at the edges of the signed recoding (zero, the largest field element,
    // digits around the 2^(c-1) borrow threshold) over repeated and identity bases.
    #[test]
    fn edge_scalars_match_msm_best() {
        let mut scalars = vec![Fr::ZERO, Fr::ONE, -Fr::ONE];
        for bit in (1..254u64).step_by(5) {
            let p = Fr::from(2).pow_vartime([bit]);
            scalars.extend([p, p - Fr::ONE, p + Fr::ONE, -p]);
        }
        let g = G1Affine::generator();
        for n in [1, 2, 3, 5, 40, scalars.len()] {
            for bases in [
                vec![g; n],
                (0..n)
                    .map(|i| if i % 3 == 0 { G1Affine::identity() } else { g })
                    .collect(),
            ] {
                for s in [&scalars[..n], &scalars[scalars.len() - n..]] {
                    // Oracle by definition: msm_best is not specified for repeated bases.
                    let want = bases
                        .iter()
                        .zip(s)
                        .fold(G1::identity(), |a, (b, s)| a + *b * *s);
                    assert_eq!(msm_pippenger(&bases, s), want, "n={n}");
                }
            }
        }
    }

    #[test]
    fn signed_digits_reconstruct() {
        for c in 2..=16usize {
            let mut digits = vec![0i32; 255usize.div_ceil(c)];
            for s in [Fr::ZERO, -Fr::ONE, sample(9).1[8]] {
                signed_digits(s.to_repr().as_ref(), c, &mut digits);
                let half = 1i32 << (c - 1);
                assert!(digits.iter().all(|&d| -half < d && d <= half));
                let radix = Fr::from(1u64 << c);
                let back = digits.iter().rev().fold(Fr::ZERO, |acc, &d| {
                    let m = Fr::from(u64::from(d.unsigned_abs()));
                    acc * radix + if d < 0 { -m } else { m }
                });
                assert_eq!(back, s, "c={c}");
            }
        }
    }

    #[test]
    fn ooc_rejects_bad_input() {
        let (bases, scalars) = sample(5);
        let bp = std::env::temp_dir().join(format!("hs_msm_bad_{}", std::process::id()));
        write_bases(&bp, &bases[..4]).unwrap();
        let run = |s: &[Fr], block| msm_ooc_bases::<G1Affine>(&bp, s, block);
        // block = 0 used to loop forever.
        let zero = run(&scalars[..4], 0).unwrap_err().kind();
        assert_eq!(zero, io::ErrorKind::InvalidInput);
        let short = run(&scalars, 2).unwrap_err().kind();
        assert_eq!(short, io::ErrorKind::UnexpectedEof);
        assert!(run(&scalars[..4], 1 << 40).is_ok());
        std::fs::remove_file(&bp).ok();
    }
}
