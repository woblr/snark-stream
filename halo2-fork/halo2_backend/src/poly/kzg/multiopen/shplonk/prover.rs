use super::{
    construct_intermediate_sets, ChallengeU, ChallengeV, ChallengeY, Commitment, RotationSet,
};
use crate::arithmetic::{
    eval_polynomial, evaluate_vanishing_polynomial, kate_division, lagrange_interpolate,
    parallelize, powers, CurveAffine,
};
use crate::helpers::SerdeCurveAffine;
use crate::poly::commitment::{Blind, ParamsProver, Prover};
use crate::poly::kzg::commitment::{KZGCommitmentScheme, ParamsKZG};
use crate::poly::query::{PolynomialPointer, ProverQuery};
use crate::poly::{Coeff, Polynomial};
use crate::transcript::{EncodedChallenge, TranscriptWrite};

use crate::multicore::{IntoParallelIterator, ParallelIterator};
use group::Curve;
use halo2_middleware::ff::Field;
use halo2_middleware::zal::traits::MsmAccel;
use halo2curves::pairing::Engine;
use halo2curves::CurveExt;
use rand_core::RngCore;
use std::fmt::Debug;
use std::io;
use std::marker::PhantomData;
use std::ops::MulAssign;

fn div_by_vanishing<F: Field>(poly: Vec<F>, roots: &[F]) -> Vec<F> {
    roots
        .iter()
        .fold(poly, |poly, point| kate_division(&poly, *point))
}

/// `acc += scale * poly`
fn add_scaled<F: Field>(acc: &mut [F], poly: &[F], scale: F) {
    parallelize(acc, |acc, start| {
        for (acc, value) in acc.iter_mut().zip(poly[start.min(poly.len())..].iter()) {
            *acc += scale * value;
        }
    });
}

struct CommitmentExtension<'a, C: CurveAffine> {
    commitment: Commitment<C::Scalar, PolynomialPointer<'a, C>>,
    low_degree_equivalent: Vec<C::Scalar>,
}

impl<'a, C: CurveAffine> Commitment<C::Scalar, PolynomialPointer<'a, C>> {
    fn extend(&self, points: &[C::Scalar]) -> CommitmentExtension<'a, C> {
        CommitmentExtension {
            commitment: self.clone(),
            low_degree_equivalent: lagrange_interpolate(points, &self.evals()[..]),
        }
    }
}

impl<'a, C: CurveAffine> CommitmentExtension<'a, C> {
    /// `acc += scale * (P(X) - R(u))`
    fn add_linearisation_contribution(
        &self,
        acc: &mut [C::Scalar],
        scale: C::Scalar,
        u: C::Scalar,
    ) -> io::Result<()> {
        self.commitment.get().poly.add_scaled_to(acc, scale)?;
        acc[0] -= scale * eval_polynomial(&self.low_degree_equivalent, u);
        Ok(())
    }

    /// `acc += scale * (P(X) - R(X))`
    fn add_quotient_contribution(&self, acc: &mut [C::Scalar], scale: C::Scalar) -> io::Result<()> {
        self.commitment.get().poly.add_scaled_to(acc, scale)?;
        for (acc, r) in acc.iter_mut().zip(self.low_degree_equivalent.iter()) {
            *acc -= scale * r;
        }
        Ok(())
    }
}

struct RotationSetExtension<'a, C: CurveAffine> {
    commitments: Vec<CommitmentExtension<'a, C>>,
    points: Vec<C::Scalar>,
}

impl<'a, C: CurveAffine> RotationSet<C::Scalar, PolynomialPointer<'a, C>> {
    fn extend(self, commitments: Vec<CommitmentExtension<'a, C>>) -> RotationSetExtension<'a, C> {
        RotationSetExtension {
            commitments,
            points: self.points,
        }
    }
}

/// Concrete KZG prover with SHPLONK variant
#[derive(Debug)]
pub struct ProverSHPLONK<'a, E: Engine> {
    params: &'a ParamsKZG<E>,
}

impl<'a, E: Engine> ProverSHPLONK<'a, E> {
    /// Given parameters creates new prover instance
    pub fn new(params: &'a ParamsKZG<E>) -> Self {
        Self { params }
    }
}

/// Create a multi-opening proof
impl<'params, E: Engine + Debug> Prover<'params, KZGCommitmentScheme<E>>
    for ProverSHPLONK<'params, E>
where
    E::Fr: Ord,
    E::G1Affine: SerdeCurveAffine<ScalarExt = <E as Engine>::Fr, CurveExt = <E as Engine>::G1>,
    E::G1: CurveExt<AffineExt = E::G1Affine>,
    E::G2Affine: SerdeCurveAffine,
{
    fn new(params: &'params ParamsKZG<E>) -> Self {
        Self { params }
    }

    /// Create a multi-opening proof
    fn create_proof_with_engine<
        'com,
        Ch: EncodedChallenge<E::G1Affine>,
        T: TranscriptWrite<E::G1Affine, Ch>,
        R,
        I,
    >(
        &self,
        engine: &impl MsmAccel<E::G1Affine>,
        _: R,
        transcript: &mut T,
        queries: I,
    ) -> io::Result<()>
    where
        I: IntoIterator<Item = ProverQuery<'com, E::G1Affine>> + Clone,
        R: RngCore,
    {
        // TODO: explore if it is safe to use same challenge
        // for different sets that are already combined with another challenge
        let y: ChallengeY<_> = transcript.squeeze_challenge_scalar();

        let intermediate_sets = construct_intermediate_sets(queries).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "queries iterator contains mismatching evaluations",
            )
        })?;
        let (rotation_sets, super_point_set) = (
            intermediate_sets.rotation_sets,
            intermediate_sets.super_point_set,
        );

        let rotation_sets: Vec<RotationSetExtension<E::G1Affine>> = rotation_sets
            .into_par_iter()
            .map(|rotation_set| {
                let commitments: Vec<CommitmentExtension<E::G1Affine>> = rotation_set
                    .commitments
                    .as_slice()
                    .into_par_iter()
                    .map(|commitment_data| commitment_data.extend(&rotation_set.points))
                    .collect();
                rotation_set.extend(commitments)
            })
            .collect();

        let v: ChallengeV<_> = transcript.squeeze_challenge_scalar();

        // Every combination below is accumulated in place, one committed polynomial at a
        // time, so the opening holds a handful of polynomials however many are opened
        // (and those on disk are never read in whole).
        let n = self.params.n as usize;
        let mut h_x = vec![E::Fr::ZERO; n];
        for (rotation_set, power_of_v) in rotation_sets.iter().zip(powers(*v)) {
            // define numerator polynomial as
            // N_i_j(X) = (P_i_j(X) - R_i_j(X))
            // and combine polynomials with same evaluation point set
            // N_i(X) = linear_combination(y, N_i_j(X))
            // where y is random scalar to combine numerator polynomials
            let mut n_x = vec![E::Fr::ZERO; n];
            for (commitment, power_of_y) in rotation_set.commitments.iter().zip(powers(*y)) {
                commitment.add_quotient_contribution(&mut n_x, power_of_y)?;
            }

            // quotient contribution of this evaluation set is
            // Q_i(X) = N_i(X) / Z_i(X) where
            // Z_i(X) = (x - r_i_0) * (x - r_i_1) * ...
            let q_x = div_by_vanishing(n_x, &rotation_set.points);
            add_scaled(&mut h_x, &q_x, power_of_v);
        }
        let h_x = Polynomial::<_, Coeff> {
            values: h_x,
            _marker: PhantomData,
        };

        let h = self
            .params
            .commit(engine, &h_x, Blind::default())
            .to_affine();
        transcript.write_point(h)?;
        let u: ChallengeU<_> = transcript.squeeze_challenge_scalar();

        let mut l_x = vec![E::Fr::ZERO; n];
        let mut z_0_diff = None;
        for (rotation_set, power_of_v) in rotation_sets.iter().zip(powers(*v)) {
            let mut diffs = super_point_set.clone();
            for point in rotation_set.points.iter() {
                diffs.remove(point);
            }
            let diffs = diffs.into_iter().collect::<Vec<_>>();

            // calculate difference vanishing polynomial evaluation
            let z_i = evaluate_vanishing_polynomial(&diffs[..], *u);
            z_0_diff.get_or_insert(z_i);

            // define inner contributor polynomial as
            // L_i_j(X) = (P_i_j(X) - r_i_j) where
            // r_i_j = R_i_j(u) is the evaluation of low degree equivalent polynomial
            // where u is random evaluation point
            // and combine polynomials with same evaluation point set
            // L_i(X) = linear_combination(y, L_i_j(X))
            // where y is random scalar to combine inner contributors,
            // scaled by difference vanishing polynomial evaluation z_i
            for (commitment, power_of_y) in rotation_set.commitments.iter().zip(powers(*y)) {
                let scale = power_of_v * z_i * power_of_y;
                commitment.add_linearisation_contribution(&mut l_x, scale, *u)?;
            }
        }

        let super_point_set = super_point_set.into_iter().collect::<Vec<_>>();
        let zt_eval = evaluate_vanishing_polynomial(&super_point_set[..], *u);
        add_scaled(&mut l_x, &h_x, -zt_eval);
        drop(h_x);

        // sanity check
        #[cfg(debug_assertions)]
        {
            let must_be_zero = eval_polynomial(&l_x, *u);
            assert_eq!(must_be_zero, E::Fr::ZERO);
        }

        let mut h_x = div_by_vanishing(l_x, &[*u]);

        // normalize coefficients by the coefficient of the first polynomial
        let z_0_diff_inv = z_0_diff.unwrap().invert().unwrap();
        for h_i in h_x.iter_mut() {
            h_i.mul_assign(z_0_diff_inv)
        }

        let h_x = Polynomial {
            values: h_x,
            _marker: PhantomData,
        };

        let h = self
            .params
            .commit(engine, &h_x, Blind::default())
            .to_affine();
        transcript.write_point(h)?;

        Ok(())
    }
}
