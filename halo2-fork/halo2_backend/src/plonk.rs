//! This module provides an implementation of a variant of (Turbo)[PLONK][plonk]
//! that is designed specifically for the polynomial commitment scheme described
//! in the [Halo][halo] paper.
//!
//! [halo]: https://eprint.iacr.org/2019/1021
//! [plonk]: https://eprint.iacr.org/2019/953

use blake2b_simd::Params as Blake2bParams;
use group::ff::{Field, FromUniformBytes, PrimeField};

use crate::arithmetic::CurveAffine;
use crate::helpers::{
    polynomial_slice_byte_length, read_polynomial_vec, write_polynomial_slice, SerdeCurveAffine,
    SerdeFormat, SerdePrimeField,
};
use crate::plonk::circuit::{ExpressionBack, PinnedConstraintSystem};
use crate::poly::{
    spilled::{Column, SpilledPoly, StoredPoly},
    Coeff, EvaluationDomain, ExtendedLagrangeCoeff, LagrangeCoeff, PinnedEvaluationDomain,
    Polynomial,
};
use crate::transcript::{ChallengeScalar, EncodedChallenge, Transcript};
pub use circuit::{ConstraintSystemBack, QueryBack, VarBack};
pub(crate) use evaluation::Evaluator;
use halo2_middleware::circuit::Any;
use std::borrow::Cow;
use std::io;

mod circuit;
mod error;
mod evaluation;
pub mod keygen;
mod lookup;
mod permutation;
pub mod prover;
mod shuffle;
mod vanishing;
pub mod verifier;

pub use error::*;

/// snark-stream: isolated out-of-core quotient benchmark (see [`evaluation::ss_bench_quotient`]).
pub use evaluation::ss_bench_quotient;

/// This is a verifying key which allows for the verification of proofs for a
/// particular circuit.
#[derive(Clone, Debug)]
pub struct VerifyingKey<C: CurveAffine> {
    /// Evaluation domain
    domain: EvaluationDomain<C::Scalar>,
    /// Commitments to fixed columns
    fixed_commitments: Vec<C>,
    /// Permutation verifying key
    permutation: permutation::VerifyingKey<C>,
    /// Constraint system
    cs: ConstraintSystemBack<C::Scalar>,
    /// Cached maximum degree of `cs` (which doesn't change after construction).
    cs_degree: usize,
    /// The representative of this `VerifyingKey` in transcripts.
    transcript_repr: C::Scalar,
}

// Current version of the VK
const VERSION: u8 = 0x04;

impl<C: SerdeCurveAffine> VerifyingKey<C>
where
    C::Scalar: SerdePrimeField + FromUniformBytes<64>,
{
    /// Writes a verifying key to a buffer.
    ///
    /// Writes a curve element according to `format`:
    /// - `Processed`: Writes a compressed curve element with coordinates in standard form.
    /// Writes a field element in standard form, with endianness specified by the
    /// `PrimeField` implementation.
    /// - Otherwise: Writes an uncompressed curve element with coordinates in Montgomery form
    /// Writes a field element into raw bytes in its internal Montgomery representation,
    /// WITHOUT performing the expensive Montgomery reduction.
    pub fn write<W: io::Write>(&self, writer: &mut W, format: SerdeFormat) -> io::Result<()> {
        // Version byte that will be checked on read.
        writer.write_all(&[VERSION])?;
        let k = &self.domain.k();
        assert!(*k <= C::Scalar::S);
        // k value fits in 1 byte
        writer.write_all(&[*k as u8])?;
        writer.write_all(&(self.fixed_commitments.len() as u32).to_le_bytes())?;
        for commitment in &self.fixed_commitments {
            commitment.write(writer, format)?;
        }
        self.permutation.write(writer, format)?;

        Ok(())
    }

    /// Reads a verification key from a buffer.
    ///
    /// Reads a curve element from the buffer and parses it according to the `format`:
    /// - `Processed`: Reads a compressed curve element and decompresses it.
    /// Reads a field element in standard form, with endianness specified by the
    /// `PrimeField` implementation, and checks that the element is less than the modulus.
    /// - `RawBytes`: Reads an uncompressed curve element with coordinates in Montgomery form.
    /// Checks that field elements are less than modulus, and then checks that the point is on the curve.
    /// - `RawBytesUnchecked`: Reads an uncompressed curve element with coordinates in Montgomery form;
    /// does not perform any checks
    pub fn read<R: io::Read>(
        reader: &mut R,
        format: SerdeFormat,
        cs: ConstraintSystemBack<C::Scalar>,
    ) -> io::Result<Self> {
        let mut version_byte = [0u8; 1];
        reader.read_exact(&mut version_byte)?;
        if VERSION != version_byte[0] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected version byte",
            ));
        }

        let mut k = [0u8; 1];
        reader.read_exact(&mut k)?;
        let k = u8::from_le_bytes(k);
        if k as u32 > C::Scalar::S {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "circuit size value (k): {} exceeds maximum: {}",
                    k,
                    C::Scalar::S
                ),
            ));
        }
        let domain = keygen::create_domain::<C>(&cs, k as u32);
        let mut num_fixed_columns = [0u8; 4];
        reader.read_exact(&mut num_fixed_columns)?;
        let num_fixed_columns = u32::from_le_bytes(num_fixed_columns);

        let fixed_commitments: Vec<_> = (0..num_fixed_columns)
            .map(|_| C::read(reader, format))
            .collect::<Result<_, _>>()?;

        let permutation = permutation::VerifyingKey::read(reader, &cs.permutation, format)?;

        Ok(Self::from_parts(domain, fixed_commitments, permutation, cs))
    }

    /// Writes a verifying key to a vector of bytes using [`Self::write`].
    pub fn to_bytes(&self, format: SerdeFormat) -> Vec<u8> {
        let mut bytes = Vec::<u8>::with_capacity(self.bytes_length(format));
        Self::write(self, &mut bytes, format).expect("Writing to vector should not fail");
        bytes
    }

    /// Reads a verification key from a slice of bytes using [`Self::read`].
    pub fn from_bytes(
        mut bytes: &[u8],
        format: SerdeFormat,
        cs: ConstraintSystemBack<C::Scalar>,
    ) -> io::Result<Self> {
        Self::read(&mut bytes, format, cs)
    }
}

impl<C: CurveAffine> VerifyingKey<C> {
    fn bytes_length(&self, format: SerdeFormat) -> usize
    where
        C: SerdeCurveAffine,
    {
        6 // bytes used for encoding VERSION(u8), "domain.k"(u8) & num_fixed_columns(u32)
        + (self.fixed_commitments.len() * C::byte_length(format))
        + self.permutation.bytes_length(format)
    }

    fn from_parts(
        domain: EvaluationDomain<C::Scalar>,
        fixed_commitments: Vec<C>,
        permutation: permutation::VerifyingKey<C>,
        cs: ConstraintSystemBack<C::Scalar>,
    ) -> Self
    where
        C::ScalarExt: FromUniformBytes<64>,
    {
        // Compute cached values.
        let cs_degree = cs.degree();

        let mut vk = Self {
            domain,
            fixed_commitments,
            permutation,
            cs,
            cs_degree,
            // Temporary, this is not pinned.
            transcript_repr: C::Scalar::ZERO,
        };

        let mut hasher = Blake2bParams::new()
            .hash_length(64)
            .personal(b"Halo2-Verify-Key")
            .to_state();

        let s = format!("{:?}", vk.pinned());

        hasher.update(&(s.len() as u64).to_le_bytes());
        hasher.update(s.as_bytes());

        // Hash in final Blake2bState
        vk.transcript_repr = C::Scalar::from_uniform_bytes(hasher.finalize().as_array());

        vk
    }

    /// Hashes a verification key into a transcript.
    pub fn hash_into<E: EncodedChallenge<C>, T: Transcript<C, E>>(
        &self,
        transcript: &mut T,
    ) -> io::Result<()> {
        transcript.common_scalar(self.transcript_repr)?;

        Ok(())
    }

    /// Obtains a pinned representation of this verification key that contains
    /// the minimal information necessary to reconstruct the verification key.
    pub fn pinned(&self) -> PinnedVerificationKey<'_, C> {
        PinnedVerificationKey {
            base_modulus: C::Base::MODULUS,
            scalar_modulus: C::Scalar::MODULUS,
            domain: self.domain.pinned(),
            fixed_commitments: &self.fixed_commitments,
            permutation: &self.permutation,
            cs: self.cs.pinned(),
        }
    }

    /// Returns commitments of fixed polynomials
    pub fn fixed_commitments(&self) -> &Vec<C> {
        &self.fixed_commitments
    }

    /// Returns commitments of permutation polynomials
    pub fn permutation_commitments(&self) -> &[C] {
        self.permutation.commitments()
    }

    /// Returns `ConstraintSystem`
    pub fn cs(&self) -> &ConstraintSystemBack<C::Scalar> {
        &self.cs
    }

    /// Returns representative of this `VerifyingKey` in transcripts
    pub fn transcript_repr(&self) -> C::Scalar {
        self.transcript_repr
    }
}

/// Minimal representation of a verification key that can be used to identify
/// its active contents.
#[allow(dead_code)]
#[derive(Debug)]
pub struct PinnedVerificationKey<'a, C: CurveAffine> {
    base_modulus: &'static str,
    scalar_modulus: &'static str,
    domain: PinnedEvaluationDomain<'a, C::Scalar>,
    cs: PinnedConstraintSystem<'a, C::Scalar>,
    fixed_commitments: &'a Vec<C>,
    permutation: &'a permutation::VerifyingKey<C>,
}

/// This is a proving key which allows for the creation of proofs for a
/// particular circuit.
#[derive(Clone, Debug)]
pub struct ProvingKey<C: CurveAffine> {
    vk: VerifyingKey<C>,
    l0: Polynomial<C::Scalar, ExtendedLagrangeCoeff>,
    l_last: Polynomial<C::Scalar, ExtendedLagrangeCoeff>,
    l_active_row: Polynomial<C::Scalar, ExtendedLagrangeCoeff>,
    fixed_values: Vec<Polynomial<C::Scalar, LagrangeCoeff>>,
    fixed_polys: Vec<Polynomial<C::Scalar, Coeff>>,
    fixed_cosets: Vec<Polynomial<C::Scalar, ExtendedLagrangeCoeff>>,
    permutation: permutation::ProvingKey<C>,
    ev: Evaluator<C>,
    /// Set when the polynomials above have been moved to disk and are empty.
    spilled: Option<std::sync::Arc<evaluation::SpilledKey>>,
}

impl<C: CurveAffine> ProvingKey<C> {
    /// Move every polynomial of the key to scratch files in `dir`. The prover then
    /// reads them from there as it needs them, a column or less at a time, and keeps its
    /// own polynomials in `dir` too; the proof is unchanged. A key already on disk is left as it is. Such a key cannot be
    /// serialized.
    pub fn spill(&mut self, dir: &std::path::Path) -> io::Result<()> {
        if self.spilled.is_some() {
            return Ok(());
        }
        fn all<F: PrimeField, B>(
            dir: &std::path::Path,
            polys: &[Polynomial<F, B>],
        ) -> io::Result<Vec<SpilledPoly>> {
            polys.iter().map(|p| SpilledPoly::create(dir, p)).collect()
        }
        let spilled = evaluation::SpilledKey {
            dir: dir.to_path_buf(),
            l0: SpilledPoly::create(dir, &self.l0)?,
            l_last: SpilledPoly::create(dir, &self.l_last)?,
            l_active_row: SpilledPoly::create(dir, &self.l_active_row)?,
            fixed_values: all(dir, &self.fixed_values)?,
            fixed_polys: all(dir, &self.fixed_polys)?,
            fixed_cosets: all(dir, &self.fixed_cosets)?,
            permutations: all(dir, &self.permutation.permutations)?,
            permutation_polys: all(dir, &self.permutation.polys)?,
            permutation_cosets: all(dir, &self.permutation.cosets)?,
        };

        for coset in [&mut self.l0, &mut self.l_last, &mut self.l_active_row] {
            coset.values = vec![];
        }
        self.fixed_values = vec![];
        self.fixed_polys = vec![];
        self.fixed_cosets = vec![];
        self.permutation = permutation::ProvingKey::empty();
        self.spilled = Some(std::sync::Arc::new(spilled));
        Ok(())
    }

    /// The fixed columns' values.
    fn fixed_values(&self) -> Vec<Column<'_, C::Scalar, LagrangeCoeff>> {
        Column::all(
            &self.fixed_values,
            self.spilled.as_deref().map(|s| &s.fixed_values),
        )
    }

    /// The fixed columns in coefficient form.
    fn fixed_polys(&self) -> Vec<Column<'_, C::Scalar, Coeff>> {
        Column::all(
            &self.fixed_polys,
            self.spilled.as_deref().map(|s| &s.fixed_polys),
        )
    }

    /// The permutation columns' values.
    fn permutations(&self) -> Vec<Column<'_, C::Scalar, LagrangeCoeff>> {
        Column::all(
            &self.permutation.permutations,
            self.spilled.as_deref().map(|s| &s.permutations),
        )
    }

    /// The permutation columns in coefficient form.
    fn permutation_polys(&self) -> Vec<Column<'_, C::Scalar, Coeff>> {
        Column::all(
            &self.permutation.polys,
            self.spilled.as_deref().map(|s| &s.permutation_polys),
        )
    }

    /// Keep one of the prover's own polynomials for later: where the key is.
    fn store<B: Clone + Send + Sync>(
        &self,
        poly: Polynomial<C::Scalar, B>,
    ) -> io::Result<StoredPoly<C::Scalar, B>> {
        Ok(match &self.spilled {
            Some(spilled) => StoredPoly::Spilled(SpilledPoly::create(&spilled.dir, &poly)?),
            None => StoredPoly::Resident(poly),
        })
    }
}

/// The `kind` columns for evaluating `expressions`, indexed as usual. Of those on disk
/// only the ones the expressions query are read, and the others are empty.
fn load_queried<'a, F: PrimeField>(
    columns: &[Column<'a, F, LagrangeCoeff>],
    kind: Any,
    expressions: &[ExpressionBack<F>],
) -> io::Result<Vec<Cow<'a, Polynomial<F, LagrangeCoeff>>>> {
    let queried = std::cell::RefCell::new(vec![false; columns.len()]);
    for expression in expressions {
        expression.evaluate(
            &|_| (),
            &|var| match var {
                VarBack::Query(q) if q.column.column_type == kind => {
                    queried.borrow_mut()[q.column.index] = true
                }
                _ => (),
            },
            &|_| (),
            &|_, _| (),
            &|_, _| (),
        );
    }
    columns
        .iter()
        .zip(queried.into_inner())
        .map(|(column, queried)| match (column, queried) {
            (Column::Spilled(_), false) => {
                Ok(Cow::Owned(Polynomial::new_lagrange_from_vec(vec![])))
            }
            _ => column.load(),
        })
        .collect()
}

impl<C: CurveAffine> ProvingKey<C>
where
    C::Scalar: FromUniformBytes<64>,
{
    /// Get the underlying [`VerifyingKey`].
    pub fn get_vk(&self) -> &VerifyingKey<C> {
        &self.vk
    }

    /// Gets the total number of bytes in the serialization of `self`
    fn bytes_length(&self, format: SerdeFormat) -> usize
    where
        C: SerdeCurveAffine,
    {
        let scalar_len = C::Scalar::default().to_repr().as_ref().len();
        self.vk.bytes_length(format)
            + 12 // bytes used for encoding the length(u32) of "l0", "l_last" & "l_active_row" polys
            + scalar_len * (self.l0.len() + self.l_last.len() + self.l_active_row.len())
            + polynomial_slice_byte_length(&self.fixed_values)
            + polynomial_slice_byte_length(&self.fixed_polys)
            + polynomial_slice_byte_length(&self.fixed_cosets)
            + self.permutation.bytes_length()
    }
}

impl<C: SerdeCurveAffine> ProvingKey<C>
where
    C::Scalar: SerdePrimeField + FromUniformBytes<64>,
{
    /// Writes a proving key to a buffer.
    ///
    /// Writes a curve element according to `format`:
    /// - `Processed`: Writes a compressed curve element with coordinates in standard form.
    /// Writes a field element in standard form, with endianness specified by the
    /// `PrimeField` implementation.
    /// - Otherwise: Writes an uncompressed curve element with coordinates in Montgomery form
    /// Writes a field element into raw bytes in its internal Montgomery representation,
    /// WITHOUT performing the expensive Montgomery reduction.
    /// Does so by first writing the verifying key and then serializing the rest of the data (in the form of field polynomials)
    pub fn write<W: io::Write>(&self, writer: &mut W, format: SerdeFormat) -> io::Result<()> {
        if self.spilled.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                "a proving key that is on disk cannot be serialized",
            ));
        }
        self.vk.write(writer, format)?;
        self.l0.write(writer, format)?;
        self.l_last.write(writer, format)?;
        self.l_active_row.write(writer, format)?;
        write_polynomial_slice(&self.fixed_values, writer, format)?;
        write_polynomial_slice(&self.fixed_polys, writer, format)?;
        write_polynomial_slice(&self.fixed_cosets, writer, format)?;
        self.permutation.write(writer, format)?;
        Ok(())
    }

    /// Reads a proving key from a buffer.
    /// Does so by reading verification key first, and then deserializing the rest of the file into the remaining proving key data.
    ///
    /// Reads a curve element from the buffer and parses it according to the `format`:
    /// - `Processed`: Reads a compressed curve element and decompresses it.
    /// Reads a field element in standard form, with endianness specified by the
    /// `PrimeField` implementation, and checks that the element is less than the modulus.
    /// - `RawBytes`: Reads an uncompressed curve element with coordinates in Montgomery form.
    /// Checks that field elements are less than modulus, and then checks that the point is on the curve.
    /// - `RawBytesUnchecked`: Reads an uncompressed curve element with coordinates in Montgomery form;
    /// does not perform any checks
    pub fn read<R: io::Read>(
        reader: &mut R,
        format: SerdeFormat,
        cs: ConstraintSystemBack<C::Scalar>,
    ) -> io::Result<Self> {
        let vk = VerifyingKey::<C>::read::<R>(reader, format, cs)?;
        let l0 = Polynomial::read(reader, format)?;
        let l_last = Polynomial::read(reader, format)?;
        let l_active_row = Polynomial::read(reader, format)?;
        let fixed_values = read_polynomial_vec(reader, format)?;
        let fixed_polys = read_polynomial_vec(reader, format)?;
        let fixed_cosets = read_polynomial_vec(reader, format)?;
        let permutation = permutation::ProvingKey::read(reader, format)?;
        let ev = Evaluator::new(vk.cs());
        Ok(Self {
            vk,
            l0,
            l_last,
            l_active_row,
            fixed_values,
            fixed_polys,
            fixed_cosets,
            permutation,
            ev,
            spilled: None,
        })
    }

    /// [`Self::read`], with every polynomial going straight to a scratch file in `dir`
    /// (see [`Self::spill`]), without any of them ever being in RAM.
    pub fn read_spilled<R: io::Read>(
        reader: &mut R,
        format: SerdeFormat,
        cs: ConstraintSystemBack<C::Scalar>,
        dir: &std::path::Path,
    ) -> io::Result<Self> {
        let vk = VerifyingKey::<C>::read::<R>(reader, format, cs)?;
        // In the order `Self::write` puts them.
        let one = |reader: &mut R| SpilledPoly::read::<R, C::Scalar>(reader, format, dir);
        let all = |reader: &mut R| SpilledPoly::read_vec::<R, C::Scalar>(reader, format, dir);
        let spilled = evaluation::SpilledKey {
            dir: dir.to_path_buf(),
            l0: one(reader)?,
            l_last: one(reader)?,
            l_active_row: one(reader)?,
            fixed_values: all(reader)?,
            fixed_polys: all(reader)?,
            fixed_cosets: all(reader)?,
            permutations: all(reader)?,
            permutation_polys: all(reader)?,
            permutation_cosets: all(reader)?,
        };
        let ev = Evaluator::new(vk.cs());
        let empty = || Polynomial {
            values: vec![],
            _marker: std::marker::PhantomData,
        };
        Ok(Self {
            vk,
            l0: empty(),
            l_last: empty(),
            l_active_row: empty(),
            fixed_values: vec![],
            fixed_polys: vec![],
            fixed_cosets: vec![],
            permutation: permutation::ProvingKey::empty(),
            ev,
            spilled: Some(std::sync::Arc::new(spilled)),
        })
    }

    /// Writes a proving key to a vector of bytes using [`Self::write`].
    pub fn to_bytes(&self, format: SerdeFormat) -> Vec<u8> {
        let mut bytes = Vec::<u8>::with_capacity(self.bytes_length(format));
        Self::write(self, &mut bytes, format).expect("Writing to vector should not fail");
        bytes
    }

    /// Reads a proving key from a slice of bytes using [`Self::read`].
    pub fn from_bytes(
        mut bytes: &[u8],
        format: SerdeFormat,
        cs: ConstraintSystemBack<C::Scalar>,
    ) -> io::Result<Self> {
        Self::read(&mut bytes, format, cs)
    }
}

impl<C: CurveAffine> VerifyingKey<C> {
    /// Get the underlying [`EvaluationDomain`].
    pub fn get_domain(&self) -> &EvaluationDomain<C::Scalar> {
        &self.domain
    }
}

/// Verifier challenge value, used to keep lookup columns linearly independent
///
/// Ref: https://zcash.github.io/halo2/design/proving-system/circuit-commitments.html
#[derive(Clone, Copy, Debug)]
pub(crate) struct Theta;
pub(crate) type ChallengeTheta<F> = ChallengeScalar<F, Theta>;

/// Verifier challenge value, used to commit permutation polynomials
///
/// Ref: https://zcash.github.io/halo2/design/proving-system/permutation.html
#[derive(Clone, Copy, Debug)]
pub(crate) struct Beta;
pub(crate) type ChallengeBeta<F> = ChallengeScalar<F, Beta>;

/// Verifier challenge value, used to commit permutation polynomials
///
/// Ref: https://zcash.github.io/halo2/design/proving-system/permutation.html
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gamma;
pub(crate) type ChallengeGamma<F> = ChallengeScalar<F, Gamma>;

/// Verifier challenge value, used to build quotient polynomial
///
/// Ref: https://zcash.github.io/halo2/design/proving-system/vanishing.html
#[derive(Clone, Copy, Debug)]
pub(crate) struct Y;
pub(crate) type ChallengeY<F> = ChallengeScalar<F, Y>;

/// Verifier challenge value, used for multipoint opening argument
///
/// Ref: https://zcash.github.io/halo2/design/proving-system/multipoint-opening.html
#[derive(Clone, Copy, Debug)]
pub(crate) struct X;
pub(crate) type ChallengeX<F> = ChallengeScalar<F, X>;
