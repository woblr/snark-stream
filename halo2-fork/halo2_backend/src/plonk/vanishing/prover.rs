use std::{borrow::Cow, collections::HashMap, iter};

use crate::plonk::Error;
use group::Curve;
use halo2_middleware::ff::{Field, PrimeField};
use halo2_middleware::zal::{impls::PlonkEngine, traits::MsmAccel};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

use super::Argument;
use crate::{
    arithmetic::{parallelize, powers, CurveAffine},
    multicore::current_num_threads,
    plonk::{ChallengeX, ProvingKey},
    poly::{
        commitment::{Blind, ParamsProver},
        spilled::{SpilledCoset, StoredPoly},
        Coeff, EvaluationDomain, ExtendedLagrangeCoeff, Polynomial, ProverQuery,
    },
    transcript::{EncodedChallenge, TranscriptWrite},
};

pub(in crate::plonk) struct Committed<C: CurveAffine> {
    random_poly: StoredPoly<C::Scalar, Coeff>,
}

/// The numerator of the quotient over the extended domain, before the division by
/// `X^n - 1`, wherever it was computed.
pub(in crate::plonk) enum Quotient<F> {
    Resident(Polynomial<F, ExtendedLagrangeCoeff>),
    Spilled(SpilledCoset),
}

impl<F: PrimeField> Quotient<F> {
    pub(in crate::plonk) fn load(
        &self,
    ) -> std::io::Result<Cow<'_, Polynomial<F, ExtendedLagrangeCoeff>>> {
        Ok(match self {
            Self::Resident(h) => Cow::Borrowed(h),
            Self::Spilled(h) => Cow::Owned(h.load()?),
        })
    }
}

pub(in crate::plonk) struct Constructed<C: CurveAffine> {
    h_pieces: Vec<StoredPoly<C::Scalar, Coeff>>,
    committed: Committed<C>,
}

pub(in crate::plonk) struct Evaluated<C: CurveAffine> {
    h_poly: Polynomial<C::Scalar, Coeff>,
    committed: Committed<C>,
}

impl<C: CurveAffine> Argument<C> {
    pub(in crate::plonk) fn commit<
        P: ParamsProver<C>,
        E: EncodedChallenge<C>,
        R: RngCore,
        T: TranscriptWrite<C, E>,
    >(
        engine: &impl MsmAccel<C>,
        params: &P,
        pk: &ProvingKey<C>,
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Committed<C>, Error> {
        let domain = &pk.vk.domain;
        // Sample a random polynomial of degree n - 1
        let n = 1usize << domain.k() as usize;
        let mut rand_vec = vec![C::Scalar::ZERO; n];

        let num_threads = current_num_threads();
        let chunk_size = n / num_threads;
        let thread_seeds = (0..)
            .step_by(chunk_size + 1)
            .take(n % num_threads)
            .chain(
                (chunk_size != 0)
                    .then(|| ((n % num_threads) * (chunk_size + 1)..).step_by(chunk_size))
                    .into_iter()
                    .flatten(),
            )
            .take(num_threads)
            .zip(iter::repeat_with(|| {
                let mut seed = [0u8; 32];
                rng.fill_bytes(&mut seed);
                ChaCha20Rng::from_seed(seed)
            }))
            .collect::<HashMap<_, _>>();

        parallelize(&mut rand_vec, |chunk, offset| {
            let mut rng = thread_seeds[&offset].clone();
            chunk
                .iter_mut()
                .for_each(|v| *v = C::Scalar::random(&mut rng));
        });

        let random_poly: Polynomial<C::Scalar, Coeff> = domain.coeff_from_vec(rand_vec);

        // Sample a random blinding factor
        let random_blind = Blind(C::Scalar::random(rng));

        // Commit
        let c = params
            .commit(engine, &random_poly, random_blind)
            .to_affine();
        transcript.write_point(c)?;

        Ok(Committed {
            random_poly: pk.store(random_poly)?,
        })
    }
}

impl<C: CurveAffine> Committed<C> {
    pub(in crate::plonk) fn construct<
        P: ParamsProver<C>,
        E: EncodedChallenge<C>,
        R: RngCore,
        T: TranscriptWrite<C, E>,
        M: MsmAccel<C>,
    >(
        self,
        engine: &PlonkEngine<C, M>,
        params: &P,
        domain: &EvaluationDomain<C::Scalar>,
        h_poly: Quotient<C::Scalar>,
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Constructed<C>, Error> {
        let h_blinds: Vec<_> = (0..domain.get_quotient_poly_degree())
            .map(|_| Blind(C::Scalar::random(&mut rng)))
            .collect();
        let mut h_blinds = h_blinds.into_iter();
        // Compute the commitment to the next h(X) piece
        let mut h_commitments_projective = vec![];
        let mut commit = |h_piece: &Polynomial<C::Scalar, Coeff>| {
            let blind = h_blinds.next().expect("a blind for each piece");
            h_commitments_projective.push(params.commit(&engine.msm_backend, h_piece, blind));
        };

        let h_pieces: Vec<_> = match h_poly {
            Quotient::Resident(h_poly) => {
                // Divide by t(X) = X^{params.n} - 1.
                let h_poly = domain.divide_by_vanishing_poly(h_poly);

                // Obtain final h(X) polynomial
                let mut h_poly = domain.extended_to_coeff(h_poly);

                // Truncate it to match the size of the quotient polynomial; the
                // evaluation domain might be slightly larger than necessary because
                // it always lies on a power-of-two boundary.
                h_poly.truncate(
                    ((1u64 << domain.k()) as usize) * domain.get_quotient_poly_degree(),
                );

                // Split h(X) up into pieces, from the end so that each can be released as
                // it is copied: only one piece is ever held twice.
                let n = params.n() as usize;
                let mut h_pieces: Vec<_> = (0..h_poly.len() / n)
                    .rev()
                    .map(|i| {
                        let piece = h_poly.split_off(i * n);
                        h_poly.shrink_to_fit();
                        domain.coeff_from_vec(piece)
                    })
                    .collect();
                h_pieces.reverse();
                h_pieces.iter().for_each(&mut commit);
                h_pieces.into_iter().map(StoredPoly::Resident).collect()
            }
            // The same division and split, with one piece in RAM at a time.
            Quotient::Spilled(h_poly) => h_poly
                .into_quotient_pieces(domain, &mut commit)?
                .into_iter()
                .map(StoredPoly::Spilled)
                .collect(),
        };

        let mut h_commitments = vec![C::identity(); h_commitments_projective.len()];
        C::Curve::batch_normalize(&h_commitments_projective, &mut h_commitments);

        // Hash each h(X) piece
        for c in h_commitments {
            transcript.write_point(c)?;
        }

        Ok(Constructed {
            h_pieces,
            committed: self,
        })
    }
}

impl<C: CurveAffine> Constructed<C> {
    pub(in crate::plonk) fn evaluate<E: EncodedChallenge<C>, T: TranscriptWrite<C, E>>(
        self,
        x: ChallengeX<C>,
        xn: C::Scalar,
        domain: &EvaluationDomain<C::Scalar>,
        transcript: &mut T,
    ) -> Result<Evaluated<C>, Error> {
        let mut h_poly = domain.empty_coeff();
        for (piece, power_of_xn) in self.h_pieces.iter().zip(powers(xn)) {
            piece.column().add_scaled_to(&mut h_poly, power_of_xn)?;
        }

        let random_eval = self.committed.random_poly.column().eval(*x)?;
        transcript.write_scalar(random_eval)?;

        Ok(Evaluated {
            h_poly,
            committed: self.committed,
        })
    }
}

impl<C: CurveAffine> Evaluated<C> {
    pub(in crate::plonk) fn open(
        &self,
        x: ChallengeX<C>,
    ) -> impl Iterator<Item = ProverQuery<'_, C>> + Clone {
        iter::empty()
            .chain(Some(ProverQuery {
                point: *x,
                poly: (&self.h_poly).into(),
            }))
            .chain(Some(ProverQuery {
                point: *x,
                poly: self.committed.random_poly.column(),
            }))
    }
}
