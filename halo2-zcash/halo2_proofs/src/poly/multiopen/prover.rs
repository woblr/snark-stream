use super::super::{
    commitment::{self, Blind, Params},
    Coeff, Column, Polynomial,
};
use super::{
    construct_intermediate_sets, ChallengeX1, ChallengeX2, ChallengeX3, ChallengeX4, ColumnQuery,
    ProverQuery, Query,
};

use crate::arithmetic::{eval_polynomial, kate_division, CurveAffine};
use crate::transcript::{EncodedChallenge, TranscriptWrite};

use ff::Field;
use group::Curve;
use rand_core::RngCore;
use std::borrow::Cow;
use std::hash::Hash;
use std::io;
use std::marker::PhantomData;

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
    open(params, rng, transcript, queries)
}

/// A query for a polynomial, in RAM or on disk, and its blinding factor.
pub(crate) trait OpeningQuery<F: Clone>: Query<F, Eval = ()> {
    fn load(opened: &Self::Commitment) -> io::Result<Cow<'_, Polynomial<F, Coeff>>>;
    fn blind(opened: &Self::Commitment) -> Blind<F>;
}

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
    let mut q_polys: Vec<Option<Polynomial<C::Scalar, Coeff>>> = vec![None; point_sets.len()];
    let mut q_blinds = vec![Blind(C::Scalar::ZERO); point_sets.len()];

    for commitment_data in poly_map.into_iter() {
        let set_idx = commitment_data.set_index;
        let new_poly = Q::load(&commitment_data.commitment)?;
        q_polys[set_idx] = Some(match q_polys[set_idx].take() {
            Some(poly) => poly * *x_1 + &*new_poly,
            None => new_poly.into_owned(),
        });
        q_blinds[set_idx] *= *x_1;
        q_blinds[set_idx] += Q::blind(&commitment_data.commitment);
    }

    let q_prime_poly = point_sets
        .iter()
        .zip(q_polys.iter())
        .fold(None, |q_prime_poly, (points, poly)| {
            // Every set has a point.
            let (first, rest) = points.split_first().unwrap();
            let mut poly = rest.iter().fold(
                kate_division(&poly.as_ref().unwrap()[..], *first),
                |poly, point| kate_division(&poly, *point),
            );
            poly.resize(params.n as usize, C::Scalar::ZERO);
            let poly = Polynomial {
                values: poly,
                _marker: PhantomData,
            };

            if q_prime_poly.is_none() {
                Some(poly)
            } else {
                q_prime_poly.map(|q_prime_poly| q_prime_poly * *x_2 + &poly)
            }
        })
        .unwrap();

    let q_prime_blind = Blind(C::Scalar::random(&mut rng));
    let q_prime_commitment = params.commit(&q_prime_poly, q_prime_blind).to_affine();

    transcript.write_point(q_prime_commitment)?;

    let x_3: ChallengeX3<_> = transcript.squeeze_challenge_scalar();

    // Prover sends u_i for all i, which correspond to the evaluation
    // of each Q polynomial commitment at x_3.
    for q_i_poly in &q_polys {
        transcript.write_scalar(eval_polynomial(q_i_poly.as_ref().unwrap(), *x_3))?;
    }

    let x_4: ChallengeX4<_> = transcript.squeeze_challenge_scalar();

    let (p_poly, p_poly_blind) = q_polys.into_iter().zip(q_blinds).fold(
        (q_prime_poly, q_prime_blind),
        |(q_prime_poly, q_prime_blind), (poly, blind)| {
            (
                q_prime_poly * *x_4 + &poly.unwrap(),
                Blind((q_prime_blind.0 * &(*x_4)) + &blind.0),
            )
        },
    );

    commitment::create_proof(params, rng, transcript, &p_poly, p_poly_blind, *x_3)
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
