use std::{io, iter, path::Path};

use group::{ff::WithSmallOrderMulGroup, Curve};

use super::{Argument, ProvingKey, VerifyingKey};
use crate::{
    arithmetic::{parallelize, CurveAffine},
    plonk::{Any, Column, Error},
    poly::{
        self,
        commitment::{Blind, Params},
        EvaluationDomain, LagrangeCoeff, Polynomial,
    },
};

#[derive(Debug)]
pub(crate) struct Assembly {
    columns: Vec<Column<Any>>,
    /// The next cell of the cycle that each cell is in, as its column and row.
    pub(crate) mapping: Vec<Vec<(u32, u32)>>,
    aux: Vec<Vec<(u32, u32)>>,
    sizes: Vec<Vec<u32>>,
}

impl Assembly {
    pub(crate) fn new(n: usize, p: &Argument) -> Self {
        // Initialize the copy vector to keep track of copy constraints in all
        // the permutation arguments.
        let mut columns = vec![];
        for i in 0..p.columns.len() {
            // Computes [(i, 0), (i, 1), ..., (i, n - 1)]
            columns.push((0..n).map(|j| (i as u32, j as u32)).collect());
        }

        // Before any equality constraints are applied, every cell in the permutation is
        // in a 1-cycle; therefore mapping and aux are identical, because every cell is
        // its own distinguished element.
        Assembly {
            columns: p.columns.clone(),
            mapping: columns.clone(),
            aux: columns,
            sizes: vec![vec![1; n]; p.columns.len()],
        }
    }

    pub(crate) fn copy(
        &mut self,
        left_column: Column<Any>,
        left_row: usize,
        right_column: Column<Any>,
        right_row: usize,
    ) -> Result<(), Error> {
        let left_column = self
            .columns
            .iter()
            .position(|c| c == &left_column)
            .ok_or(Error::ColumnNotInPermutation(left_column))?;
        let right_column = self
            .columns
            .iter()
            .position(|c| c == &right_column)
            .ok_or(Error::ColumnNotInPermutation(right_column))?;

        // Check bounds
        if left_row >= self.mapping[left_column].len()
            || right_row >= self.mapping[right_column].len()
        {
            return Err(Error::BoundsFailure);
        }

        // See book/src/design/permutation.md for a description of this algorithm.

        let mut left_cycle = self.aux[left_column][left_row];
        let mut right_cycle = self.aux[right_column][right_row];

        // If left and right are in the same cycle, do nothing.
        if left_cycle == right_cycle {
            return Ok(());
        }

        let size = |(column, row): (u32, u32)| self.sizes[column as usize][row as usize];
        let merged = size(left_cycle) + size(right_cycle);
        if size(left_cycle) < size(right_cycle) {
            std::mem::swap(&mut left_cycle, &mut right_cycle);
        }

        // Merge the right cycle into the left one.
        self.sizes[left_cycle.0 as usize][left_cycle.1 as usize] = merged;
        let mut i = right_cycle;
        loop {
            let (column, row) = (i.0 as usize, i.1 as usize);
            self.aux[column][row] = left_cycle;
            i = self.mapping[column][row];
            if i == right_cycle {
                break;
            }
        }

        let tmp = self.mapping[left_column][left_row];
        self.mapping[left_column][left_row] = self.mapping[right_column][right_row];
        self.mapping[right_column][right_row] = tmp;

        Ok(())
    }

    /// The permutation polynomials, computed one by one from the description in the
    /// assembly.
    fn into_polys<F: WithSmallOrderMulGroup<3>>(
        self,
        domain: &EvaluationDomain<F>,
    ) -> impl Iterator<Item = Polynomial<F, LagrangeCoeff>> + '_ {
        let mapping = self.mapping;
        // The rest of the assembly is only needed to build the mapping.
        drop((self.aux, self.sizes));

        // Compute [omega^0, omega^1, ..., omega^{params.n - 1}]
        let mut omega_powers = domain.empty_lagrange();
        let mut cur = F::ONE;
        for power in omega_powers.iter_mut() {
            *power = cur;
            cur *= &domain.get_omega();
        }
        // Compute [\delta^0, \delta^1, ..., \delta^m]
        let deltas: Vec<_> = iter::successors(Some(F::ONE), |delta| Some(*delta * F::DELTA))
            .take(mapping.len())
            .collect();

        mapping.into_iter().map(move |mapping| {
            let mut poly = domain.empty_lagrange();
            parallelize(&mut poly, |poly, start| {
                for (value, (i, j)) in poly.iter_mut().zip(&mapping[start..]) {
                    *value = deltas[*i as usize] * omega_powers[*j as usize];
                }
            });
            poly
        })
    }

    pub(crate) fn build_vk<C: CurveAffine>(
        self,
        params: &Params<C>,
        domain: &EvaluationDomain<C::Scalar>,
    ) -> VerifyingKey<C> {
        VerifyingKey {
            commitments: self
                .into_polys(domain)
                .map(|poly| params.commit_lagrange(&poly, Blind::default()).to_affine())
                .collect(),
        }
    }

    pub(crate) fn build_pk<C: CurveAffine>(
        self,
        domain: &EvaluationDomain<C::Scalar>,
        scratch: Option<&Path>,
    ) -> io::Result<ProvingKey<C>> {
        let mut permutations = vec![];
        let mut polys = vec![];
        let mut cosets = vec![];
        for permutation_poly in self.into_polys(domain) {
            permutations.push(poly::Column::store(permutation_poly.clone(), scratch)?);
            let poly = domain.lagrange_to_coeff(permutation_poly);
            cosets.push(poly::Column::extend(domain, &poly, scratch)?);
            polys.push(poly::Column::store(poly, scratch)?);
        }
        Ok(ProvingKey {
            permutations,
            polys,
            cosets,
        })
    }
}
