//! snark-stream: polynomials kept in scratch files, and columns that may live either
//! there or in RAM.

use std::borrow::Cow;
use std::marker::PhantomData;

use group::ff::PrimeField;

use super::{Coeff, Polynomial};
use crate::arithmetic::{eval_polynomial, parallelize};
use crate::helpers::{SerdeFormat, SerdePrimeField};

/// The values of a polynomial, in any basis, in a scratch file as canonical
/// `PrimeField::to_repr` records. Field-generic, so it works at the generic prover
/// call sites without a `SerdeObject` bound; only the part being read is resident.
#[derive(Debug)]
pub(crate) struct SpilledPoly {
    f: std::fs::File,
    size: usize,
    width: usize,
}

impl SpilledPoly {
    /// Records converted per read or write, so that moving a column does not hold a
    /// second full copy of it as bytes.
    const CHUNK: usize = 1 << 13;

    /// `size` zeros.
    pub(crate) fn zeroed<F: PrimeField>(dir: &std::path::Path, size: usize) -> std::io::Result<Self> {
        let width = F::Repr::default().as_ref().len();
        let f = halo2_stream::disk::scratch_file(dir)?;
        f.set_len((size * width) as u64)?;
        Ok(Self { f, size, width })
    }

    pub(crate) fn create<F: PrimeField>(dir: &std::path::Path, vals: &[F]) -> std::io::Result<Self> {
        let poly = Self::zeroed::<F>(dir, vals.len())?;
        poly.write_at(0, vals)?;
        Ok(poly)
    }

    /// Read a polynomial as [`Polynomial::read`] does, a chunk at a time.
    pub(crate) fn read<R: std::io::Read, F: SerdePrimeField>(
        reader: &mut R,
        format: SerdeFormat,
        dir: &std::path::Path,
    ) -> std::io::Result<Self> {
        let mut size = [0u8; 4];
        reader.read_exact(&mut size)?;
        let poly = Self::zeroed::<F>(dir, u32::from_be_bytes(size) as usize)?;
        for start in (0..poly.size).step_by(Self::CHUNK) {
            let chunk = (start..poly.size.min(start + Self::CHUNK))
                .map(|_| F::read(reader, format))
                .collect::<std::io::Result<Vec<_>>>()?;
            poly.write_at(start, &chunk)?;
        }
        Ok(poly)
    }

    /// Read polynomials as [`crate::helpers::read_polynomial_vec`] does.
    pub(crate) fn read_vec<R: std::io::Read, F: SerdePrimeField>(
        reader: &mut R,
        format: SerdeFormat,
        dir: &std::path::Path,
    ) -> std::io::Result<Vec<Self>> {
        let mut len = [0u8; 4];
        reader.read_exact(&mut len)?;
        (0..u32::from_be_bytes(len))
            .map(|_| Self::read::<R, F>(reader, format, dir))
            .collect()
    }

    pub(crate) fn write_at<F: PrimeField>(&self, start: usize, vals: &[F]) -> std::io::Result<()> {
        use std::os::unix::fs::FileExt;
        let mut buf = vec![0u8; vals.len().min(Self::CHUNK) * self.width];
        for (n, chunk) in vals.chunks(Self::CHUNK).enumerate() {
            let bytes = &mut buf[..chunk.len() * self.width];
            for (v, c) in chunk.iter().zip(bytes.chunks_exact_mut(self.width)) {
                c.copy_from_slice(v.to_repr().as_ref());
            }
            let off = start + n * Self::CHUNK;
            self.f.write_all_at(bytes, (off * self.width) as u64)?;
        }
        Ok(())
    }

    /// The window `[start - halo, start - halo + wl)` (mod `size`), wrapping at the
    /// boundary — exactly the range the in-RAM `win` closure builds.
    pub(crate) fn window<F: PrimeField>(
        &self,
        start: usize,
        halo: usize,
        wl: usize,
    ) -> std::io::Result<Vec<F>> {
        use std::os::unix::fs::FileExt;
        let mut out = Vec::with_capacity(wl);
        let mut cur = (start as i64 - halo as i64).rem_euclid(self.size as i64) as usize;
        let mut buf = vec![0u8; wl.min(Self::CHUNK) * self.width];
        while out.len() < wl {
            let run = (wl - out.len()).min(self.size - cur).min(Self::CHUNK);
            let bytes = &mut buf[..run * self.width];
            self.f.read_exact_at(bytes, (cur * self.width) as u64)?;
            for c in bytes.chunks_exact(self.width) {
                let mut repr = F::Repr::default();
                repr.as_mut().copy_from_slice(c);
                out.push(Option::<F>::from(F::from_repr(repr)).expect("canonical repr"));
            }
            cur = (cur + run) % self.size;
        }
        Ok(out)
    }

    /// `f(out[i], self[i])` for every `i`, in parallel, reading a chunk at a time.
    fn for_each_chunk<F: PrimeField>(
        &self,
        out: &mut [F],
        f: impl Fn(&mut F, F) + Sync,
    ) -> std::io::Result<()> {
        let failed = std::sync::Mutex::new(None);
        parallelize(out, |out, start| {
            for (n, out) in out.chunks_mut(Self::CHUNK).enumerate() {
                match self.window::<F>(start + n * Self::CHUNK, 0, out.len()) {
                    Ok(values) => out.iter_mut().zip(values).for_each(|(o, v)| f(o, v)),
                    Err(e) => {
                        *failed.lock().unwrap() = Some(e);
                        return;
                    }
                }
            }
        });
        failed.into_inner().unwrap().map_or(Ok(()), Err)
    }
}

/// A column of the proving key, wherever it lives.
#[derive(Debug)]
pub(crate) enum Column<'a, F, B> {
    Resident(&'a Polynomial<F, B>),
    Spilled(&'a SpilledPoly),
}

// Not derived: that would ask for `F: Copy` and `B: Copy`, which references do not need.
impl<F, B> Clone for Column<'_, F, B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<F, B> Copy for Column<'_, F, B> {}

/// Whether both are the same column, not whether they hold the same values.
impl<F, B> PartialEq for Column<'_, F, B> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Resident(a), Self::Resident(b)) => std::ptr::eq(*a, *b),
            (Self::Spilled(a), Self::Spilled(b)) => std::ptr::eq(*a, *b),
            _ => false,
        }
    }
}

impl<'a, F, B> From<&'a Polynomial<F, B>> for Column<'a, F, B> {
    fn from(poly: &'a Polynomial<F, B>) -> Self {
        Self::Resident(poly)
    }
}

impl<'a, F: PrimeField, B: Clone + Send + Sync> Column<'a, F, B> {
    pub(crate) fn all(
        resident: &'a [Polynomial<F, B>],
        spilled: Option<&'a Vec<SpilledPoly>>,
    ) -> Vec<Self> {
        match spilled {
            Some(polys) => polys.iter().map(Self::Spilled).collect(),
            None => resident.iter().map(Self::Resident).collect(),
        }
    }

    /// The whole column, read into RAM if it is not there already.
    pub(crate) fn load(&self) -> std::io::Result<Cow<'a, Polynomial<F, B>>> {
        let poly = match self {
            Self::Resident(poly) => return Ok(Cow::Borrowed(poly)),
            Self::Spilled(poly) => poly,
        };
        let mut values = vec![F::ZERO; poly.size];
        poly.for_each_chunk(&mut values, |value, stored| *value = stored)?;
        Ok(Cow::Owned(Polynomial {
            values,
            _marker: PhantomData,
        }))
    }
}

impl<F: PrimeField> Column<'_, F, Coeff> {
    /// The polynomial at `point`.
    pub(crate) fn eval(&self, point: F) -> std::io::Result<F> {
        let poly = match self {
            Self::Resident(poly) => return Ok(eval_polynomial(poly, point)),
            Self::Spilled(poly) => poly,
        };
        // Horner over each chunk, then over the chunks' values.
        let step = SpilledPoly::CHUNK;
        let mut parts = vec![Ok(F::ZERO); poly.size.div_ceil(step)];
        parallelize(&mut parts, |parts, first| {
            for (i, part) in parts.iter_mut().enumerate() {
                let start = (first + i) * step;
                *part = poly
                    .window::<F>(start, 0, step.min(poly.size - start))
                    .map(|c| c.iter().rev().fold(F::ZERO, |acc, c| acc * point + c))
                    .map_err(|e| e.kind());
            }
        });
        let point = point.pow_vartime([step as u64]);
        parts
            .into_iter()
            .rev()
            .try_fold(F::ZERO, |acc, part| Ok(acc * point + part?))
    }

    /// `acc += scale * self`, without a second copy of the polynomial.
    pub(crate) fn add_scaled_to(&self, acc: &mut [F], scale: F) -> std::io::Result<()> {
        match self {
            Self::Resident(poly) => {
                assert!(poly.len() <= acc.len());
                parallelize(&mut acc[..poly.len()], |acc, start| {
                    for (acc, value) in acc.iter_mut().zip(poly[start..].iter()) {
                        *acc += scale * value;
                    }
                });
                Ok(())
            }
            Self::Spilled(poly) => {
                assert!(poly.size <= acc.len());
                poly.for_each_chunk(&mut acc[..poly.size], |acc, value| *acc += scale * value)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2_middleware::ff::Field;
    use halo2curves::bn256::Fr;
    use rand_core::OsRng;

    #[test]
    fn spilled_column_matches_resident() {
        let dir = std::env::temp_dir();
        // Around the chunk boundary, and shorter than the thread count.
        for n in [1, 3, SpilledPoly::CHUNK, 2 * SpilledPoly::CHUNK + 5] {
            let poly = Polynomial::<Fr, Coeff> {
                values: (0..n).map(|_| Fr::random(OsRng)).collect(),
                _marker: PhantomData,
            };
            let file = SpilledPoly::create(&dir, &poly).unwrap();
            let (resident, spilled) = (Column::Resident(&poly), Column::Spilled(&file));
            assert!(resident != spilled && spilled == spilled.clone());

            assert_eq!(spilled.load().unwrap().values, poly.values);
            let x = Fr::random(OsRng);
            assert_eq!(spilled.eval(x).unwrap(), resident.eval(x).unwrap());

            let start: Vec<_> = (0..n + 2).map(|_| Fr::random(OsRng)).collect();
            let (mut a, mut b) = (start.clone(), start.clone());
            resident.add_scaled_to(&mut a, x).unwrap();
            spilled.add_scaled_to(&mut b, x).unwrap();
            assert_eq!(a, b);
            assert_eq!(a[0], start[0] + x * poly[0]);
            assert_eq!(a[n..], start[n..]);
        }
    }

    #[test]
    fn reads_what_polynomials_write() {
        let polys: Vec<_> = [0, 1, SpilledPoly::CHUNK + 1]
            .map(|n| Polynomial::<Fr, Coeff> {
                values: (0..n).map(|_| Fr::random(OsRng)).collect(),
                _marker: PhantomData,
            })
            .into();
        for format in [SerdeFormat::Processed, SerdeFormat::RawBytes] {
            let mut bytes = vec![];
            crate::helpers::write_polynomial_slice(&polys, &mut bytes, format).unwrap();
            let read = |bytes: &mut &[u8]| {
                SpilledPoly::read_vec::<_, Fr>(bytes, format, &std::env::temp_dir())
            };
            let mut rest = &bytes[..];
            let files = read(&mut rest).unwrap();
            assert!(rest.is_empty());
            assert_eq!(files.len(), polys.len());
            for (file, poly) in files.iter().zip(&polys) {
                let column = Column::<Fr, Coeff>::Spilled(file);
                assert_eq!(column.load().unwrap().values, poly.values);
            }
            assert!(read(&mut &bytes[..bytes.len() - 1]).is_err());
        }
    }

    #[test]
    fn truncated_scratch_file_is_an_error() {
        let file = SpilledPoly::create(&std::env::temp_dir(), &[Fr::ONE; 100]).unwrap();
        file.f.set_len(64).unwrap();
        let column = Column::<Fr, Coeff>::Spilled(&file);
        assert!(column.load().is_err());
        assert!(column.eval(Fr::ONE).is_err());
        assert!(column.add_scaled_to(&mut [Fr::ZERO; 100], Fr::ONE).is_err());
    }
}
