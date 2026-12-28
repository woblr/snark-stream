use super::super::{
    commitment::{self, Blind, Params},
    Coeff, Column, Polynomial,
};
use super::{
    construct_intermediate_sets, ChallengeX1, ChallengeX2, ChallengeX3, ChallengeX4, ColumnQuery,
    ProverQuery, Query,
};

use crate::arithmetic::{eval_polynomial, kate_division_in_place, CurveAffine};
use crate::transcript::{EncodedChallenge, TranscriptWrite};

use ff::Field;
use group::Curve;
use rand_core::RngCore;
use std::borrow::Cow;
use std::hash::Hash;
use std::io;
use std::path::Path;

/// Create a multi-opening proof
pub fn create_proof<
    'a,
    I,
    C: CurveAffine,
    E: EncodedChallenge<C>,
    R: RngCore,
    T: TranscriptWrite<C, E>,
>(
    params: &Params<C>,
    rng: R,
    transcript: &mut T,
    queries: I,
) -> io::Result<()>
where
    I: IntoIterator<Item = ProverQuery<'a, C>> + Clone,
{
    open(params, rng, transcript, queries, None)
}

/// A query for a polynomial, in RAM or on disk, and its blinding factor.
pub(crate) trait OpeningQuery<F: Clone>: Query<F, Eval = ()> {
    fn load(opened: &Self::Commitment) -> io::Result<Cow<'_, Polynomial<F, Coeff>>>;
    fn blind(opened: &Self::Commitment) -> Blind<F>;
}

/// Creates the proof with no more than two of the polynomials in RAM at a time, if they
/// are on disk and there is a directory to keep their combinations in.
pub(crate) fn open<
    I,
    Q: OpeningQuery<C::Scalar>,
    C: CurveAffine,
    E: EncodedChallenge<C>,
    R: RngCore,
    T: TranscriptWrite<C, E>,
>(
    params: &Params<C>,
    mut rng: R,
    transcript: &mut T,
    queries: I,
    scratch: Option<&Path>,
) -> io::Result<()>
where
    I: IntoIterator<Item = Q> + Clone,
{
    let x_1: ChallengeX1<_> = transcript.squeeze_challenge_scalar();
    let x_2: ChallengeX2<_> = transcript.squeeze_challenge_scalar();

    let (poly_map, point_sets) =
        construct_intermediate_sets::<_, _, Q>(queries).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "queries iterator contains mismatching evaluations",
            )
        })?;

    // Collapse openings at same point sets together into single openings using
    // x_1 challenge.
    let mut q_polys = Vec::with_capacity(point_sets.len());
    let mut q_blinds = vec![Blind(C::Scalar::ZERO); point_sets.len()];

    for (set_idx, q_blind) in q_blinds.iter_mut().enumerate() {
        let mut q_poly: Option<Polynomial<C::Scalar, Coeff>> = None;
        for commitment_data in poly_map.iter().filter(|data| data.set_index == set_idx) {
            let new_poly = Q::load(&commitment_data.commitment)?;
            q_poly = Some(match q_poly {
                Some(poly) => poly * *x_1 + &*new_poly,
                None => new_poly.into_owned(),
            });
            *q_blind *= *x_1;
            *q_blind += Q::blind(&commitment_data.commitment);
        }
        // Every set is that of some polynomial.
        q_polys.push(Column::store(q_poly.unwrap(), scratch)?);
    }

    let mut q_prime_poly: Option<Polynomial<C::Scalar, Coeff>> = None;
    for (points, poly) in point_sets.iter().zip(&q_polys) {
        let mut poly = poly.load()?.into_owned();
        for point in points {
            kate_division_in_place(&mut poly, *point);
        }
        q_prime_poly = Some(match q_prime_poly {
            Some(q_prime_poly) => q_prime_poly * *x_2 + &poly,
            None => poly,
        });
    }
    let q_prime_poly = q_prime_poly.unwrap();

    let q_prime_blind = Blind(C::Scalar::random(&mut rng));
    let q_prime_commitment = params.commit(&q_prime_poly, q_prime_blind).to_affine();

    transcript.write_point(q_prime_commitment)?;

    let x_3: ChallengeX3<_> = transcript.squeeze_challenge_scalar();

    // Prover sends u_i for all i, which correspond to the evaluation
    // of each Q polynomial commitment at x_3.
    for q_i_poly in &q_polys {
        transcript.write_scalar(eval_polynomial(&q_i_poly.load()?, *x_3))?;
    }

    let x_4: ChallengeX4<_> = transcript.squeeze_challenge_scalar();

    let mut p_poly = q_prime_poly;
    let mut p_poly_blind = q_prime_blind;
    for (poly, blind) in q_polys.into_iter().zip(q_blinds) {
        p_poly = p_poly * *x_4 + &*poly.load()?;
        p_poly_blind = Blind((p_poly_blind.0 * &(*x_4)) + &blind.0);
    }

    let p_poly = Cow::Owned(p_poly);
    commitment::open(params, rng, transcript, p_poly, p_poly_blind, *x_3)
}

#[doc(hidden)]
#[derive(Copy, Clone)]
pub struct PolynomialPointer<'a, C: CurveAffine> {
    poly: &'a Polynomial<C::Scalar, Coeff>,
    blind: commitment::Blind<C::Scalar>,
}

impl<'a, C: CurveAffine> PartialEq for PolynomialPointer<'a, C> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.poly, other.poly)
    }
}

impl<'a, C: CurveAffine> Eq for PolynomialPointer<'a, C> {}

impl<'a, C: CurveAffine> Hash for PolynomialPointer<'a, C> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(self.poly, state)
    }
}

impl<'a, C: CurveAffine> Query<C::Scalar> for ProverQuery<'a, C> {
    type Commitment = PolynomialPointer<'a, C>;
    type Eval = ();

    fn get_point(&self) -> C::Scalar {
        self.point
    }
    fn get_eval(&self) {}
    fn get_commitment(&self) -> Self::Commitment {
        PolynomialPointer {
            poly: self.poly,
            blind: self.blind,
        }
    }
}

impl<'a, C: CurveAffine> OpeningQuery<C::Scalar> for ProverQuery<'a, C> {
    fn load<'b>(
        opened: &'b PolynomialPointer<'a, C>,
    ) -> io::Result<Cow<'b, Polynomial<C::Scalar, Coeff>>> {
        Ok(Cow::Borrowed(opened.poly))
    }
    fn blind(opened: &PolynomialPointer<'a, C>) -> Blind<C::Scalar> {
        opened.blind
    }
}

#[derive(Copy, Clone)]
pub(crate) struct ColumnPointer<'a, C: CurveAffine> {
    poly: &'a Column<'static, C::Scalar, Coeff>,
    blind: Blind<C::Scalar>,
}

impl<'a, C: CurveAffine> PartialEq for ColumnPointer<'a, C> {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.poly, other.poly)
    }
}

impl<'a, C: CurveAffine> OpeningQuery<C::Scalar> for ColumnQuery<'a, C> {
    fn load<'b>(
        opened: &'b ColumnPointer<'a, C>,
    ) -> io::Result<Cow<'b, Polynomial<C::Scalar, Coeff>>> {
        opened.poly.load()
    }
    fn blind(opened: &ColumnPointer<'a, C>) -> Blind<C::Scalar> {
        opened.blind
    }
}

impl<'a, C: CurveAffine> Eq for ColumnPointer<'a, C> {}

impl<'a, C: CurveAffine> Hash for ColumnPointer<'a, C> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::ptr::hash(self.poly, state)
    }
}

impl<'a, C: CurveAffine> Query<C::Scalar> for ColumnQuery<'a, C> {
    type Commitment = ColumnPointer<'a, C>;
    type Eval = ();

    fn get_point(&self) -> C::Scalar {
        self.point
    }
    fn get_eval(&self) {}
    fn get_commitment(&self) -> Self::Commitment {
        ColumnPointer {
            poly: self.poly,
            blind: self.blind,
        }
    }
}
