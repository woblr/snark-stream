//! snark-stream: the generators of the commitment scheme, in RAM or in a scratch file.

use std::fs::File;
use std::io;
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use ff::{Field, PrimeField};
use group::Curve;

use crate::arithmetic::{parallelize, Coordinates, CurveAffine, Multiexp};
use crate::poly::column::{scratch_file, write_back_at};

/// Points handled at once: 1 MiB of them on disk.
const CHUNK: usize = 1 << 14;

/// Points in RAM, or in a file as their two coordinates. The identity, which has none, is
/// two zeros there; that is not a point of either curve.
#[derive(Clone, Debug)]
pub(crate) enum Generators<C: CurveAffine> {
    Resident(Vec<C>),
    Spilled { file: Arc<File>, len: usize },
}

fn width<C: CurveAffine>() -> usize {
    <C::Base as PrimeField>::Repr::default().as_ref().len()
}

impl<C: CurveAffine> Generators<C> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Generators::Resident(points) => points.len(),
            Generators::Spilled { len, .. } => *len,
        }
    }

    /// Write `len` points to a scratch file in `dir`, asking for one after the other.
    pub(crate) fn spill(
        len: usize,
        dir: &Path,
        mut next: impl FnMut() -> io::Result<C>,
    ) -> io::Result<Self> {
        let file = scratch_file(dir)?;
        let width = width::<C>();
        let mut buf = vec![0u8; CHUNK.min(len) * 2 * width];
        for start in (0..len).step_by(CHUNK) {
            let bytes = &mut buf[..CHUNK.min(len - start) * 2 * width];
            for record in bytes.chunks_exact_mut(2 * width) {
                let coordinates = Option::from(next()?.coordinates());
                let (x, y) = coordinates
                    .map_or((C::Base::ZERO, C::Base::ZERO), |c: Coordinates<C>| {
                        (*c.x(), *c.y())
                    });
                record[..width].copy_from_slice(x.to_repr().as_ref());
                record[width..].copy_from_slice(y.to_repr().as_ref());
            }
            write_back_at(&file, bytes, (start * 2 * width) as u64)?;
        }
        Ok(Generators::Spilled {
            file: Arc::new(file),
            len,
        })
    }

    /// Calls `f` with the points of `range`, as many at a time as are worth having in RAM.
    pub(crate) fn for_each_chunk<E: From<io::Error>>(
        &self,
        range: Range<usize>,
        mut f: impl FnMut(&[C]) -> Result<(), E>,
    ) -> Result<(), E> {
        assert!(range.end <= self.len());
        let file = match self {
            Generators::Resident(points) => return f(&points[range]),
            Generators::Spilled { file, .. } => file,
        };
        let width = width::<C>();
        let mut buf = vec![0u8; CHUNK.min(range.len()) * 2 * width];
        let mut points = vec![C::identity(); CHUNK.min(range.len())];
        for start in range.clone().step_by(CHUNK) {
            let count = CHUNK.min(range.end - start);
            let (bytes, points) = (&mut buf[..count * 2 * width], &mut points[..count]);
            file.read_exact_at(bytes, (start * 2 * width) as u64)?;
            let bytes = &*bytes;
            parallelize(points, |points, start| {
                let records = bytes[start * 2 * width..].chunks_exact(2 * width);
                for (point, record) in points.iter_mut().zip(records) {
                    *point = decode(record).expect("a scratch file holds what was written to it");
                }
            });
            f(points)?;
        }
        Ok(())
    }

    /// All the points, in RAM.
    pub(crate) fn to_vec(&self) -> Vec<C> {
        self.range_to_vec(0..self.len())
    }

    fn range_to_vec(&self, range: Range<usize>) -> Vec<C> {
        let mut all = Vec::with_capacity(range.len());
        self.for_each_chunk(range, |points| {
            all.extend_from_slice(points);
            Ok::<_, io::Error>(())
        })
        .expect("cannot read back a scratch file");
        all
    }

    /// The inner product of `coeffs` and the points of `range`.
    pub(crate) fn multiexp(&self, coeffs: &[C::Scalar], range: Range<usize>) -> C::Curve {
        assert_eq!(coeffs.len(), range.len());
        let mut sum = Multiexp::new(coeffs.len());
        let mut done = 0;
        self.for_each_chunk(range, |points| {
            sum.add(&coeffs[done..][..points.len()], points);
            done += points.len();
            Ok::<_, io::Error>(())
        })
        .expect("cannot read back a scratch file");
        sum.finish()
    }

    /// The first half of the points plus `challenge` times the second half.
    pub(crate) fn collapse(&self, challenge: C::Scalar) -> Self {
        let half = self.len() / 2;
        let mut lo = self.range_to_vec(0..half);
        let mut done = 0;
        self.for_each_chunk(half..self.len(), |hi| {
            collapse(&mut lo[done..][..hi.len()], hi, challenge);
            done += hi.len();
            Ok::<_, io::Error>(())
        })
        .expect("cannot read back a scratch file");
        Generators::Resident(lo)
    }

    /// The same as [`Self::collapse`], reusing the memory of points that are in RAM.
    pub(crate) fn into_collapsed(self, challenge: C::Scalar) -> Self {
        match self {
            Generators::Resident(mut points) => {
                let half = points.len() / 2;
                let (lo, hi) = points.split_at_mut(half);
                collapse(lo, hi, challenge);
                points.truncate(half);
                Generators::Resident(points)
            }
            spilled => spilled.collapse(challenge),
        }
    }
}

fn collapse<C: CurveAffine>(lo: &mut [C], hi: &[C], challenge: C::Scalar) {
    // Sharing an inversion between more points than this gains nothing, and the points in
    // projective coordinates take memory.
    const BATCH: usize = 1 << 10;
    parallelize(lo, |lo, start| {
        let mut sums = Vec::with_capacity(BATCH.min(lo.len()));
        for (lo, hi) in lo.chunks_mut(BATCH).zip(hi[start..].chunks(BATCH)) {
            sums.clear();
            sums.extend(
                lo.iter()
                    .zip(hi)
                    .map(|(lo, hi)| lo.to_curve() + &(*hi * challenge)),
            );
            C::Curve::batch_normalize(&sums, lo);
        }
    });
}

fn decode<C: CurveAffine>(record: &[u8]) -> Option<C> {
    let coordinate = |bytes: &[u8]| {
        let mut repr = <C::Base as PrimeField>::Repr::default();
        repr.as_mut().copy_from_slice(bytes);
        Option::<C::Base>::from(C::Base::from_repr(repr))
    };
    let (x, y) = record.split_at(record.len() / 2);
    let (x, y) = (coordinate(x)?, coordinate(y)?);
    if x.is_zero_vartime() && y.is_zero_vartime() {
        return Some(C::identity());
    }
    C::from_xy(x, y).into()
}

#[cfg(test)]
mod tests {
    use std::io;

    use ff::Field;
    use group::{prime::PrimeCurveAffine, Curve, Group};
    use pasta_curves::{Eq, EqAffine, Fp};
    use rand_core::OsRng;

    use super::{Generators, CHUNK};
    use crate::arithmetic::best_multiexp;

    #[test]
    fn same_on_disk() {
        // Distinct points spanning several chunks, with an identity among them.
        let len = 2 * CHUNK + 10;
        let step = Eq::random(OsRng);
        let mut cur = Eq::random(OsRng);
        let projective: Vec<_> = (0..len)
            .map(|_| {
                cur += step;
                cur
            })
            .collect();
        let mut points = vec![EqAffine::identity(); len];
        Eq::batch_normalize(&projective, &mut points);
        points[CHUNK + 3] = EqAffine::identity();

        let mut iter = points.iter();
        let next = || -> io::Result<EqAffine> { Ok(*iter.next().unwrap()) };
        let spilled = Generators::spill(len, &std::env::temp_dir(), next).unwrap();
        let resident = Generators::Resident(points.clone());
        assert_eq!(spilled.to_vec(), points);

        let coeffs: Vec<_> = (0..len).map(|_| Fp::random(OsRng)).collect();
        for (start, end) in [(0, len), (5, 6), (7, CHUNK + 9), (len / 2, len)] {
            let coeffs = &coeffs[start..end];
            let expected = best_multiexp(coeffs, &points[start..end]);
            assert_eq!(resident.multiexp(coeffs, start..end), expected);
            assert_eq!(spilled.multiexp(coeffs, start..end), expected);
        }

        let challenge = Fp::random(OsRng);
        let expected: Vec<_> = (0..len / 2)
            .map(|i| (points[i] + points[len / 2 + i] * challenge).to_affine())
            .collect();
        assert_eq!(spilled.collapse(challenge).to_vec(), expected);
        assert_eq!(resident.collapse(challenge).to_vec(), expected);
        assert_eq!(resident.into_collapsed(challenge).to_vec(), expected);
    }
}
