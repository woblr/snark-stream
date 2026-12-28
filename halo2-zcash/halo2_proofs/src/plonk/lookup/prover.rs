use super::super::{
    circuit::Expression, ChallengeBeta, ChallengeGamma, ChallengeTheta, ChallengeX, Error,
    ProvingKey,
};
use super::Argument;
use crate::{
    arithmetic::{eval_polynomial, parallelize, running_product, CurveAffine},
    multicore,
    plonk::PRODUCT_ROWS,
    poly::{
        self,
        commitment::{Blind, Params},
        multiopen::ColumnQuery,
        Coeff, EvaluationDomain, ExtendedLagrangeCoeff, LagrangeCoeff, Polynomial, Rotation,
    },
    transcript::{EncodedChallenge, TranscriptWrite},
};
use ff::WithSmallOrderMulGroup;
use group::{
    ff::{BatchInvert, Field},
    Curve,
};
use rand_core::RngCore;
use std::{
    iter,
    ops::{Mul, MulAssign},
};

#[derive(Debug)]
pub(in crate::plonk) struct Permuted<C: CurveAffine, Ev> {
    compressed_input_expression: poly::Column<'static, C::Scalar, LagrangeCoeff>,
    permuted_input_expression: poly::Column<'static, C::Scalar, LagrangeCoeff>,
    compressed_input_coset: poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>,
    permuted_input_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_input_coset: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    permuted_input_blind: Blind<C::Scalar>,
    compressed_table_expression: poly::Column<'static, C::Scalar, LagrangeCoeff>,
    compressed_table_coset: poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>,
    permuted_table_expression: poly::Column<'static, C::Scalar, LagrangeCoeff>,
    permuted_table_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_table_coset: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    permuted_table_blind: Blind<C::Scalar>,
}

#[derive(Debug)]
pub(in crate::plonk) struct Committed<C: CurveAffine, Ev> {
    compressed_input_coset: poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>,
    permuted_input_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_input_coset: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    permuted_input_blind: Blind<C::Scalar>,
    compressed_table_coset: poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>,
    permuted_table_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_table_coset: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    permuted_table_blind: Blind<C::Scalar>,
    product_poly: poly::Column<'static, C::Scalar, Coeff>,
    product_coset: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    product_blind: Blind<C::Scalar>,
}

pub(in crate::plonk) struct Constructed<C: CurveAffine> {
    permuted_input_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_input_blind: Blind<C::Scalar>,
    permuted_table_poly: poly::Column<'static, C::Scalar, Coeff>,
    permuted_table_blind: Blind<C::Scalar>,
    product_poly: poly::Column<'static, C::Scalar, Coeff>,
    product_blind: Blind<C::Scalar>,
}

pub(in crate::plonk) struct Evaluated<C: CurveAffine> {
    constructed: Constructed<C>,
}

impl<F: WithSmallOrderMulGroup<3> + Ord> Argument<F> {
    /// Given a Lookup with input expressions [A_0, A_1, ..., A_{m-1}] and table expressions
    /// [S_0, S_1, ..., S_{m-1}], this method
    /// - constructs A_compressed = \theta^{m-1} A_0 + theta^{m-2} A_1 + ... + \theta A_{m-2} + A_{m-1}
    ///   and S_compressed = \theta^{m-1} S_0 + theta^{m-2} S_1 + ... + \theta S_{m-2} + S_{m-1},
    /// - permutes A_compressed and S_compressed using the permute_table() helper,
    ///   obtaining A' and S', and
    /// - constructs Permuted<C> struct using permuted_input_value = A', and
    ///   permuted_table_expression = S'.
    ///
    /// The Permuted<C> struct is used to update the Lookup, and is then returned.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::plonk) fn commit_permuted<
        'a,
        C,
        E: EncodedChallenge<C>,
        Ev: Copy + Send + Sync,
        Ec: Copy + Send + Sync,
        R: RngCore,
        T: TranscriptWrite<C, E>,
    >(
        &self,
        pk: &ProvingKey<C>,
        params: &Params<C>,
        domain: &EvaluationDomain<C::Scalar>,
        value_evaluator: &poly::Evaluator<'_, Ev, C::Scalar, LagrangeCoeff>,
        coset_evaluator: &mut poly::Evaluator<'_, Ec, C::Scalar, ExtendedLagrangeCoeff>,
        theta: ChallengeTheta<C>,
        advice_values: &'a [poly::AstLeaf<Ev, LagrangeCoeff>],
        fixed_values: &'a [poly::AstLeaf<Ev, LagrangeCoeff>],
        instance_values: &'a [poly::AstLeaf<Ev, LagrangeCoeff>],
        advice_cosets: &'a [poly::AstLeaf<Ec, ExtendedLagrangeCoeff>],
        fixed_cosets: &'a [poly::AstLeaf<Ec, ExtendedLagrangeCoeff>],
        instance_cosets: &'a [poly::AstLeaf<Ec, ExtendedLagrangeCoeff>],
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Permuted<C, Ec>, Error>
    where
        C: CurveAffine<ScalarExt = F>,
        C::Curve: Mul<F, Output = C::Curve> + MulAssign<F>,
    {
        // Closure to get values of expressions and compress them
        let compress_expressions = |expressions: &[Expression<C::Scalar>]| {
            // Values of input expressions involved in the lookup
            let unpermuted_expressions: Vec<_> = expressions
                .iter()
                .map(|expression| {
                    expression.evaluate(
                        &|scalar| poly::Ast::ConstantTerm(scalar),
                        &|_| panic!("virtual selectors are removed during optimization"),
                        &|query| {
                            fixed_values[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|query| {
                            advice_values[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|query| {
                            instance_values[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|a| -a,
                        &|a, b| a + b,
                        &|a, b| a * b,
                        &|a, scalar| a * scalar,
                    )
                })
                .collect();

            let unpermuted_cosets: Vec<_> = expressions
                .iter()
                .map(|expression| {
                    expression.evaluate(
                        &|scalar| poly::Ast::ConstantTerm(scalar),
                        &|_| panic!("virtual selectors are removed during optimization"),
                        &|query| {
                            fixed_cosets[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|query| {
                            advice_cosets[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|query| {
                            instance_cosets[query.column_index]
                                .with_rotation(query.rotation)
                                .into()
                        },
                        &|a| -a,
                        &|a, b| a + b,
                        &|a, b| a * b,
                        &|a, scalar| a * scalar,
                    )
                })
                .collect();

            // Compressed version of expressions
            let compressed_expression = unpermuted_expressions.iter().fold(
                poly::Ast::ConstantTerm(C::Scalar::ZERO),
                |acc, expression| &(acc * *theta) + expression,
            );

            // Compressed version of cosets
            let compressed_coset = unpermuted_cosets.iter().fold(
                poly::Ast::<_, _, ExtendedLagrangeCoeff>::ConstantTerm(C::Scalar::ZERO),
                |acc, eval| acc * poly::Ast::ConstantTerm(*theta) + eval.clone(),
            );

            (
                compressed_coset,
                value_evaluator.evaluate(&compressed_expression, domain),
            )
        };

        // The last rows of the permuted expressions are random.
        let usable_rows = params.n as usize - (pk.vk.cs.blinding_factors() + 1);
        let blind_last_rows = |values: &mut Polynomial<_, _>, rng: &mut R| {
            for value in &mut values[usable_rows..] {
                *value = C::Scalar::random(&mut *rng);
            }
        };

        // Get values of input expressions involved in the lookup, compress and sort them
        let (compressed_input_coset, mut values) = compress_expressions(&self.input_expressions);
        let compressed_input_expression = pk.store_copy(&values)?;
        multicore::sort_unstable(&mut values[0..][..usable_rows]);
        blind_last_rows(&mut values, &mut rng);
        let permuted_input_expression = pk.store_copy(&values)?;

        // Do the same with the table expressions, and permute them to match. From here on
        // there are never more than two columns in RAM, unless that is where they stay.
        let (compressed_table_coset, mut table) = compress_expressions(&self.table_expressions);
        let compressed_table_expression = pk.store_copy(&table)?;
        multicore::sort_unstable(&mut table[0..][..usable_rows]);
        permute_table(
            &mut values[0..][..usable_rows],
            &mut table[0..][..usable_rows],
        )?;
        drop(table);
        blind_last_rows(&mut values, &mut rng);
        let permuted_table_expression = pk.store(values)?;

        // Closure to construct commitment to vector of values
        let mut commit_values = |values: &poly::Column<'static, C::Scalar, LagrangeCoeff>| {
            let values = values.load()?.into_owned();
            let blind = Blind(C::Scalar::random(&mut rng));
            let commitment = params.commit_lagrange(&values, blind).to_affine();
            let poly = domain.lagrange_to_coeff(values);
            let coset = coset_evaluator.register_poly(pk.extend(&poly)?);
            transcript.write_point(commitment)?;
            Ok::<_, Error>((pk.store(poly)?, coset, blind))
        };

        // Commit to permuted input expression
        let (permuted_input_poly, permuted_input_coset, permuted_input_blind) =
            commit_values(&permuted_input_expression)?;

        // Commit to permuted table expression
        let (permuted_table_poly, permuted_table_coset, permuted_table_blind) =
            commit_values(&permuted_table_expression)?;

        Ok(Permuted {
            compressed_input_expression,
            compressed_input_coset,
            permuted_input_expression,
            permuted_input_poly,
            permuted_input_coset,
            permuted_input_blind,
            compressed_table_expression,
            compressed_table_coset,
            permuted_table_expression,
            permuted_table_poly,
            permuted_table_coset,
            permuted_table_blind,
        })
    }
}

impl<C: CurveAffine, Ev: Copy + Send + Sync> Permuted<C, Ev> {
    /// Given a Lookup with input expressions, table expressions, and the permuted
    /// input expression and permuted table expression, this method constructs the
    /// grand product polynomial over the lookup. The grand product polynomial
    /// is used to populate the Product<C> struct. The Product<C> struct is
    /// added to the Lookup and finally returned by the method.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::plonk) fn commit_product<
        E: EncodedChallenge<C>,
        R: RngCore,
        T: TranscriptWrite<C, E>,
    >(
        self,
        pk: &ProvingKey<C>,
        params: &Params<C>,
        beta: ChallengeBeta<C>,
        gamma: ChallengeGamma<C>,
        evaluator: &mut poly::Evaluator<'_, Ev, C::Scalar, ExtendedLagrangeCoeff>,
        mut rng: R,
        transcript: &mut T,
    ) -> Result<Committed<C, Ev>, Error> {
        let blinding_factors = pk.vk.cs.blinding_factors();
        // Goal is to compute the products of fractions
        //
        // Numerator: (\theta^{m-1} a_0(\omega^i) + \theta^{m-2} a_1(\omega^i) + ... + \theta a_{m-2}(\omega^i) + a_{m-1}(\omega^i) + \beta)
        //            * (\theta^{m-1} s_0(\omega^i) + \theta^{m-2} s_1(\omega^i) + ... + \theta s_{m-2}(\omega^i) + s_{m-1}(\omega^i) + \gamma)
        // Denominator: (a'(\omega^i) + \beta) (s'(\omega^i) + \gamma)
        //
        // where a_j(X) is the jth input expression in this lookup,
        // where a'(X) is the compression of the permuted input expressions,
        // s_j(X) is the jth table expression in this lookup,
        // s'(X) is the compression of the permuted table expressions,
        // and i is the ith row of the expression.
        //
        // This needs no more than a few rows of each at a time.
        let n = params.n as usize;
        let mut z = pk.vk.domain.empty_lagrange();
        for start in (0..n).step_by(PRODUCT_ROWS) {
            let count = PRODUCT_ROWS.min(n - start);
            let permuted_input = self.permuted_input_expression.window(start, count)?;
            let permuted_table = self.permuted_table_expression.window(start, count)?;
            let compressed_input = self.compressed_input_expression.window(start, count)?;
            let compressed_table = self.compressed_table_expression.window(start, count)?;
            parallelize(&mut z[start..][..count], |fractions, start| {
                for (i, fraction) in fractions.iter_mut().enumerate() {
                    *fraction = (*beta + &permuted_input[start + i])
                        * &(*gamma + &permuted_table[start + i]);
                }
                fractions.iter_mut().batch_invert();
                for (i, fraction) in fractions.iter_mut().enumerate() {
                    *fraction *= &(compressed_input[start + i] + &*beta);
                    *fraction *= &(compressed_table[start + i] + &*gamma);
                }
            });
        }

        // The product vector is a vector of products of fractions of the form
        //
        // Numerator: (\theta^{m-1} a_0(\omega^i) + \theta^{m-2} a_1(\omega^i) + ... + \theta a_{m-2}(\omega^i) + a_{m-1}(\omega^i) + \beta)
        //            * (\theta^{m-1} s_0(\omega^i) + \theta^{m-2} s_1(\omega^i) + ... + \theta s_{m-2}(\omega^i) + s_{m-1}(\omega^i) + \gamma)
        // Denominator: (a'(\omega^i) + \beta) (s'(\omega^i) + \gamma)
        //
        // where there are m input expressions and m table expressions,
        // a_j(\omega^i) is the jth input expression in this lookup,
        // a'j(\omega^i) is the permuted input expression,
        // s_j(\omega^i) is the jth table expression in this lookup,
        // s'(\omega^i) is the permuted table expression,
        // and i is the ith row of the expression.

        // Compute the evaluations of the lookup product polynomial
        // over our domain, starting with z[0] = 1
        running_product(&mut z, C::Scalar::ONE);
        // All rows including the "last" row, which should be a boolean (and ideally 1,
        // else soundness is broken), are followed by random blinding factors.
        for value in &mut z[n - blinding_factors..] {
            *value = C::Scalar::random(&mut rng);
        }

        #[cfg(feature = "sanity-checks")]
        // This test works only with intermediate representations in this method.
        // It can be used for debugging purposes.
        {
            // While in Lagrange basis, check that product is correctly constructed
            let u = (params.n as usize) - (blinding_factors + 1);
            let permuted_input_expression = self.permuted_input_expression.load()?;
            let permuted_table_expression = self.permuted_table_expression.load()?;
            let compressed_input_expression = self.compressed_input_expression.load()?;
            let compressed_table_expression = self.compressed_table_expression.load()?;

            // l_0(X) * (1 - z(X)) = 0
            assert_eq!(z[0], C::Scalar::ONE);

            // z(\omega X) (a'(X) + \beta) (s'(X) + \gamma)
            // - z(X) (\theta^{m-1} a_0(X) + ... + a_{m-1}(X) + \beta) (\theta^{m-1} s_0(X) + ... + s_{m-1}(X) + \gamma)
            for i in 0..u {
                let mut left = z[i + 1];
                let permuted_input_value = &permuted_input_expression[i];

                let permuted_table_value = &permuted_table_expression[i];

                left *= &(*beta + permuted_input_value);
                left *= &(*gamma + permuted_table_value);

                let mut right = z[i];
                let mut input_term = compressed_input_expression[i];

                let mut table_term = compressed_table_expression[i];

                input_term += &(*beta);
                table_term += &(*gamma);
                right *= &(input_term * &table_term);

                assert_eq!(left, right);
            }

            // l_last(X) * (z(X)^2 - z(X)) = 0
            // Assertion will fail only when soundness is broken, in which
            // case this z[u] value will be zero. (bad!)
            assert_eq!(z[u], C::Scalar::ONE);
        }

        let product_blind = Blind(C::Scalar::random(rng));
        let product_commitment = params.commit_lagrange(&z, product_blind).to_affine();
        let z = pk.vk.domain.lagrange_to_coeff(z);
        let product_coset = evaluator.register_poly(pk.extend(&z)?);
        let product_poly = pk.store(z)?;

        // Hash product commitment
        transcript.write_point(product_commitment)?;

        Ok(Committed::<C, _> {
            compressed_input_coset: self.compressed_input_coset,
            permuted_input_poly: self.permuted_input_poly,
            permuted_input_coset: self.permuted_input_coset,
            permuted_input_blind: self.permuted_input_blind,
            compressed_table_coset: self.compressed_table_coset,
            permuted_table_poly: self.permuted_table_poly,
            permuted_table_coset: self.permuted_table_coset,
            permuted_table_blind: self.permuted_table_blind,
            product_poly,
            product_coset,
            product_blind,
        })
    }
}

impl<'a, C: CurveAffine, Ev: Copy + Send + Sync + 'a> Committed<C, Ev> {
    /// Given a Lookup with input expressions, table expressions, permuted input
    /// expression, permuted table expression, and grand product polynomial, this
    /// method constructs constraints that must hold between these values.
    /// This method returns the constraints as a vector of ASTs for polynomials in
    /// the extended evaluation domain.
    pub(in crate::plonk) fn construct(
        self,
        beta: ChallengeBeta<C>,
        gamma: ChallengeGamma<C>,
        l0: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
        l_blind: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
        l_last: poly::AstLeaf<Ev, ExtendedLagrangeCoeff>,
    ) -> (
        Constructed<C>,
        impl Iterator<Item = poly::Ast<Ev, C::Scalar, ExtendedLagrangeCoeff>> + 'a,
    ) {
        let active_rows = poly::Ast::one() - (poly::Ast::from(l_last) + l_blind);
        let beta = poly::Ast::ConstantTerm(*beta);
        let gamma = poly::Ast::ConstantTerm(*gamma);

        let expressions = iter::empty()
            // l_0(X) * (1 - z(X)) = 0
            .chain(Some((poly::Ast::one() - self.product_coset) * l0))
            // l_last(X) * (z(X)^2 - z(X)) = 0
            .chain(Some(
                (poly::Ast::from(self.product_coset) * self.product_coset - self.product_coset)
                    * l_last,
            ))
            // (1 - (l_last(X) + l_blind(X))) * (
            //   z(\omega X) (a'(X) + \beta) (s'(X) + \gamma)
            //   - z(X) (\theta^{m-1} a_0(X) + ... + a_{m-1}(X) + \beta) (\theta^{m-1} s_0(X) + ... + s_{m-1}(X) + \gamma)
            // ) = 0
            .chain({
                // z(\omega X) (a'(X) + \beta) (s'(X) + \gamma)
                let left: poly::Ast<_, _, _> = poly::Ast::<_, C::Scalar, _>::from(
                    self.product_coset.with_rotation(Rotation::next()),
                ) * (poly::Ast::from(self.permuted_input_coset)
                    + beta.clone())
                    * (poly::Ast::from(self.permuted_table_coset) + gamma.clone());

                //  z(X) (\theta^{m-1} a_0(X) + ... + a_{m-1}(X) + \beta) (\theta^{m-1} s_0(X) + ... + s_{m-1}(X) + \gamma)
                let right: poly::Ast<_, _, _> = poly::Ast::from(self.product_coset)
                    * (self.compressed_input_coset + beta)
                    * (self.compressed_table_coset + gamma);

                Some((left - right) * active_rows.clone())
            })
            // Check that the first values in the permuted input expression and permuted
            // fixed expression are the same.
            // l_0(X) * (a'(X) - s'(X)) = 0
            .chain(Some(
                (poly::Ast::from(self.permuted_input_coset) - self.permuted_table_coset) * l0,
            ))
            // Check that each value in the permuted lookup input expression is either
            // equal to the value above it, or the value at the same index in the
            // permuted table expression.
            // (1 - (l_last + l_blind)) * (a′(X) − s′(X))⋅(a′(X) − a′(\omega^{-1} X)) = 0
            .chain(Some(
                (poly::Ast::<_, C::Scalar, _>::from(self.permuted_input_coset)
                    - self.permuted_table_coset)
                    * (poly::Ast::from(self.permuted_input_coset)
                        - self.permuted_input_coset.with_rotation(Rotation::prev()))
                    * active_rows,
            ));

        (
            Constructed {
                permuted_input_poly: self.permuted_input_poly,
                permuted_input_blind: self.permuted_input_blind,
                permuted_table_poly: self.permuted_table_poly,
                permuted_table_blind: self.permuted_table_blind,
                product_poly: self.product_poly,
                product_blind: self.product_blind,
            },
            expressions,
        )
    }
}

impl<C: CurveAffine> Constructed<C> {
    pub(in crate::plonk) fn evaluate<E: EncodedChallenge<C>, T: TranscriptWrite<C, E>>(
        self,
        pk: &ProvingKey<C>,
        x: ChallengeX<C>,
        transcript: &mut T,
    ) -> Result<Evaluated<C>, Error> {
        let domain = &pk.vk.domain;
        let x_inv = domain.rotate_omega(*x, Rotation::prev());
        let x_next = domain.rotate_omega(*x, Rotation::next());

        let product_poly = self.product_poly.load()?;
        let product_eval = eval_polynomial(&product_poly, *x);
        let product_next_eval = eval_polynomial(&product_poly, x_next);
        drop(product_poly);
        let permuted_input_poly = self.permuted_input_poly.load()?;
        let permuted_input_eval = eval_polynomial(&permuted_input_poly, *x);
        let permuted_input_inv_eval = eval_polynomial(&permuted_input_poly, x_inv);
        drop(permuted_input_poly);
        let permuted_table_eval = eval_polynomial(&self.permuted_table_poly.load()?, *x);

        // Hash each advice evaluation
        for eval in iter::empty()
            .chain(Some(product_eval))
            .chain(Some(product_next_eval))
            .chain(Some(permuted_input_eval))
            .chain(Some(permuted_input_inv_eval))
            .chain(Some(permuted_table_eval))
        {
            transcript.write_scalar(eval)?;
        }

        Ok(Evaluated { constructed: self })
    }
}

impl<C: CurveAffine> Evaluated<C> {
    pub(in crate::plonk) fn open<'a>(
        &'a self,
        pk: &'a ProvingKey<C>,
        x: ChallengeX<C>,
    ) -> impl Iterator<Item = ColumnQuery<'a, C>> + Clone {
        let x_inv = pk.vk.domain.rotate_omega(*x, Rotation::prev());
        let x_next = pk.vk.domain.rotate_omega(*x, Rotation::next());

        iter::empty()
            // Open lookup product commitments at x
            .chain(Some(ColumnQuery {
                point: *x,
                poly: &self.constructed.product_poly,
                blind: self.constructed.product_blind,
            }))
            // Open lookup input commitments at x
            .chain(Some(ColumnQuery {
                point: *x,
                poly: &self.constructed.permuted_input_poly,
                blind: self.constructed.permuted_input_blind,
            }))
            // Open lookup table commitments at x
            .chain(Some(ColumnQuery {
                point: *x,
                poly: &self.constructed.permuted_table_poly,
                blind: self.constructed.permuted_table_blind,
            }))
            // Open lookup input commitments at x_inv
            .chain(Some(ColumnQuery {
                point: x_inv,
                poly: &self.constructed.permuted_input_poly,
                blind: self.constructed.permuted_input_blind,
            }))
            // Open lookup product commitments at x_next
            .chain(Some(ColumnQuery {
                point: x_next,
                poly: &self.constructed.product_poly,
                blind: self.constructed.product_blind,
            }))
    }
}

/// Given the sorted values A' of the input and S of the table, this method permutes S
/// to produce S', such that the first row in a sequence of like values in A' is the row
/// that has the corresponding value in S'.
///
/// S' takes the place of A', and S is overwritten. Values of the table that the input does
/// not use up fill the other rows, in ascending order from the last row to the first.
///
/// This method returns an error if a value of the input is not in the table.
fn permute_table<F: Ord + Copy>(input: &mut [F], table: &mut [F]) -> Result<(), Error> {
    assert_eq!(input.len(), table.len());

    // Take one of each distinct input value out of the table.
    let mut leftover = 0;
    let mut row = 0;
    for i in 0..table.len() {
        let value = table[i];
        if row < input.len() && input[row] == value {
            while row < input.len() && input[row] == value {
                row += 1;
            }
        } else {
            table[leftover] = value;
            leftover += 1;
        }
    }
    if row < input.len() {
        return Err(Error::ConstraintSystemFailure);
    }

    // A first occurrence stays where it is, as that is its value in S' as well. Going
    // backwards, the row above is still the one of A'.
    let mut leftover = table[..leftover].iter();
    for row in (1..input.len()).rev() {
        if input[row] == input[row - 1] {
            input[row] = *leftover.next().expect("as many as there are repeated rows");
        }
    }
    assert!(leftover.next().is_none());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rand_core::{OsRng, RngCore};

    use super::permute_table;

    /// What `zcash/halo2` does, with a count of each value of the table.
    fn permute_with_map(input: &[u32], table: &[u32]) -> Option<Vec<u32>> {
        let mut leftover = BTreeMap::new();
        for value in table {
            *leftover.entry(*value).or_insert(0) += 1;
        }
        let mut permuted = vec![0; input.len()];
        let mut repeated = vec![];
        for (row, value) in input.iter().enumerate() {
            if row == 0 || *value != input[row - 1] {
                permuted[row] = *value;
                *leftover.get_mut(value)? -= 1;
            } else {
                repeated.push(row);
            }
        }
        for (value, count) in leftover {
            for _ in 0..count {
                permuted[repeated.pop().unwrap()] = value;
            }
        }
        Some(permuted)
    }

    #[test]
    fn permuted_tables_match_the_map() {
        let (mut permuted, mut missing) = (0, 0);
        for round in 0..2000 {
            let len = 1 + round % 40;
            let values = |below: u32| -> Vec<u32> {
                let mut values: Vec<_> = (0..len).map(|_| OsRng.next_u32() % below).collect();
                values.sort_unstable();
                values
            };
            let mut table = values(1 + round as u32 % 23);
            let mut input = values(table.len() as u32);
            if round % 4 != 0 {
                for value in &mut input {
                    *value = table[*value as usize];
                }
            }
            let expected = permute_with_map(&input, &table);
            let result = permute_table(&mut input, &mut table);
            assert_eq!(result.is_ok(), expected.is_some());
            match expected {
                Some(expected) => {
                    assert_eq!(input, expected);
                    permuted += 1;
                }
                None => missing += 1,
            }
        }
        assert!(permuted > 1000 && missing > 100);
    }
}
