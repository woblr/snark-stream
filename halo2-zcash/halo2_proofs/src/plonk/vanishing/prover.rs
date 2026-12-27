use std::{io, iter, path::Path};

use ff::{Field, WithSmallOrderMulGroup};
use group::Curve;
use rand_core::RngCore;

use super::Argument;
use crate::{
    arithmetic::{eval_polynomial, parallelize, CurveAffine},
    plonk::{ChallengeX, ChallengeY, Error, ProvingKey},
    poly::{
        self,
        commitment::{Blind, Params},
        multiopen::ColumnQuery,
        Coeff, Column, ColumnWriter, EvaluationDomain, ExtendedLagrangeCoeff,
    },
    transcript::{EncodedChallenge, TranscriptWrite},
};

pub(in crate::plonk) struct Committed<C: CurveAffine> {
    random_poly: Column<'static, C::Scalar, Coeff>,
    random_blind: Blind<C::Scalar>,
}

pub(in crate::plonk) struct Constructed<C: CurveAffine> {
    h_pieces: Vec<Column<'static, C::Scalar, Coeff>>,
    h_blinds: Vec<Blind<C::Scalar>>,
    committed: Committed<C>,
}

pub(in crate::plonk) struct Evaluated<C: CurveAffine> {
    h_poly: Column<'static, C::Scalar, Coeff>,
    h_blind: Blind<C::Scalar>,
    committed: Committed<C>,
}

impl<C: CurveAffine> Argument<C> {
    pub(in crate::plonk) fn commit<E: EncodedChallenge<C>, R: RngCore, T: TranscriptWrite<C, E>>(
        params: &Params<C>,
        pk: &ProvingKey<C>,
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Committed<C>, Error> {
        // Sample a random polynomial of degree n - 1
        let mut random_poly = pk.vk.domain.empty_coeff();
        for coeff in random_poly.iter_mut() {
            *coeff = C::Scalar::random(&mut rng);
        }
        // Sample a random blinding factor
        let random_blind = Blind(C::Scalar::random(rng));

        // Commit
        let c = params.commit(&random_poly, random_blind).to_affine();
        transcript.write_point(c)?;

        Ok(Committed {
            random_poly: pk.store(random_poly)?,
            random_blind,
        })
    }
}

impl<C: CurveAffine> Committed<C> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::plonk) fn construct<
        E: EncodedChallenge<C>,
        Ev: Copy + Send + Sync,
        R: RngCore,
        T: TranscriptWrite<C, E>,
    >(
        self,
        params: &Params<C>,
        pk: &ProvingKey<C>,
        evaluator: poly::Evaluator<'_, Ev, C::Scalar, ExtendedLagrangeCoeff>,
        expressions: impl Iterator<Item = poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>>,
        y: ChallengeY<C>,
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Constructed<C>, Error> {
        // Evaluate the h(X) polynomial's constraint system expressions for the constraints provided
        let h_ast = poly::Ast::distribute_powers(expressions, *y); // Fold the gates together with the y challenge
        let domain = &pk.vk.domain;
        let h_pieces = match &pk.scratch {
            Some(dir) => quotient_by_cosets(&evaluator, &h_ast, domain, dir)?,
            None => {
                let h_poly = evaluator.evaluate(&h_ast, domain); // Evaluate the h(X) polynomial

                // Divide by t(X) = X^{params.n} - 1.
                let h_poly = domain.divide_by_vanishing_poly(h_poly);

                // Obtain final h(X) polynomial
                let h_poly = domain.extended_to_coeff(h_poly);

                // Split h(X) up into pieces
                h_poly
                    .chunks_exact(params.n as usize)
                    .map(|v| domain.coeff_from_vec(v.to_vec()).into())
                    .collect::<Vec<_>>()
            }
        };

        // snark-stream: compute it again from polynomials on disk, and check that nothing
        // changes.
        if pk.scratch.is_none() && std::env::var("SS_CHECK_OOC").is_ok() {
            let dir = std::env::var("SS_OOC_DIR").unwrap_or_else(|_| "/var/tmp".to_string());
            let dir = Path::new(&dir);
            let on_disk = evaluator.spill(domain, dir)?;
            let on_disk = quotient_by_cosets(&on_disk, &h_ast, domain, dir)?;
            assert_eq!(h_pieces.len(), on_disk.len());
            for (piece, on_disk) in h_pieces.iter().zip(&on_disk) {
                assert_eq!(
                    piece.load()?[..],
                    on_disk.load()?[..],
                    "SS_CHECK_OOC: the quotient differs when computed from disk"
                );
            }
            eprintln!(
                "SS_CHECK_OOC: out-of-core quotient == in-core, {} coefficients",
                h_pieces.len() * params.n as usize
            );
        }
        drop(evaluator);

        let h_blinds: Vec<_> = h_pieces
            .iter()
            .map(|_| Blind(C::Scalar::random(&mut rng)))
            .collect();

        // Compute commitments to each h(X) piece
        let h_commitments_projective: Vec<_> = h_pieces
            .iter()
            .zip(h_blinds.iter())
            .map(|(h_piece, blind)| Ok(params.commit(&*h_piece.load()?, *blind)))
            .collect::<io::Result<_>>()?;
        let mut h_commitments = vec![C::identity(); h_commitments_projective.len()];
        C::Curve::batch_normalize(&h_commitments_projective, &mut h_commitments);
        let h_commitments = h_commitments;

        // Hash each h(X) piece
        for c in h_commitments.iter() {
            transcript.write_point(*c)?;
        }

        Ok(Constructed {
            h_pieces,
            h_blinds,
            committed: self,
        })
    }
}

/// The pieces of the quotient, computed one coset of the base domain at a time: that takes
/// about two of the pieces in RAM, where the whole extended domain takes all of them.
fn quotient_by_cosets<Ev: Copy + Send + Sync, F: WithSmallOrderMulGroup<3>>(
    evaluator: &poly::Evaluator<'_, Ev, F, ExtendedLagrangeCoeff>,
    h_ast: &poly::Ast<Ev, F, ExtendedLagrangeCoeff>,
    domain: &EvaluationDomain<F>,
    dir: &Path,
) -> io::Result<Vec<Column<'static, F, Coeff>>> {
    let remainders = (0..domain.quotient_cosets())
        .map(|i| {
            let values = evaluator.evaluate_on_coset(h_ast, domain, i);
            let remainder = domain.coeff_from_vec(domain.divide_on_coset(values, i));
            Column::store(remainder, Some(dir))
        })
        .collect::<io::Result<Vec<Column<'_, F, Coeff>>>>()?;

    const CHUNK: usize = 1 << 13;
    let n = remainders.first().map_or(0, Column::len);
    let mut pieces = remainders
        .iter()
        .map(|_| ColumnWriter::new(dir))
        .collect::<io::Result<Vec<_>>>()?;
    let combine = domain.quotient_from_cosets();
    for start in (0..n).step_by(CHUNK) {
        let chunks = remainders
            .iter()
            .map(|remainder| remainder.window(start, CHUNK.min(n - start)))
            .collect::<io::Result<Vec<_>>>()?;
        for (piece, factors) in pieces.iter_mut().zip(&combine) {
            let mut sum = vec![F::ZERO; chunks[0].len()];
            parallelize(&mut sum, |sum, start| {
                for (chunk, factor) in chunks.iter().zip(factors) {
                    for (sum, value) in sum.iter_mut().zip(&chunk[start..]) {
                        *sum += *value * factor;
                    }
                }
            });
            piece.append(&sum)?;
        }
    }
    Ok(pieces.into_iter().map(ColumnWriter::finish).collect())
}

impl<C: CurveAffine> Constructed<C> {
    pub(in crate::plonk) fn evaluate<E: EncodedChallenge<C>, T: TranscriptWrite<C, E>>(
        self,
        x: ChallengeX<C>,
        xn: C::Scalar,
        pk: &ProvingKey<C>,
        transcript: &mut T,
    ) -> Result<Evaluated<C>, Error> {
        let mut h_poly = pk.vk.domain.empty_coeff();
        for piece in self.h_pieces.iter().rev() {
            h_poly = h_poly * xn + &*piece.load()?;
        }
        let h_poly = pk.store(h_poly)?;

        let h_blind = self
            .h_blinds
            .iter()
            .rev()
            .fold(Blind(C::Scalar::ZERO), |acc, eval| acc * Blind(xn) + *eval);

        let random_eval = eval_polynomial(&self.committed.random_poly.load()?, *x);
        transcript.write_scalar(random_eval)?;

        Ok(Evaluated {
            h_poly,
            h_blind,
            committed: self.committed,
        })
    }
}

impl<C: CurveAffine> Evaluated<C> {
    pub(in crate::plonk) fn open(
        &self,
        x: ChallengeX<C>,
    ) -> impl Iterator<Item = ColumnQuery<'_, C>> + Clone {
        iter::empty()
            .chain(Some(ColumnQuery {
                point: *x,
                poly: &self.h_poly,
                blind: self.h_blind,
            }))
            .chain(Some(ColumnQuery {
                point: *x,
                poly: &self.committed.random_poly,
                blind: self.committed.random_blind,
            }))
    }
}
