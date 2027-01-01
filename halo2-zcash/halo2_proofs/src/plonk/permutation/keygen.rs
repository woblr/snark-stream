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

/// The copy constraints, as the cycles of equal cells. A cell is the number
/// `column * n + row`: these tables are in RAM while the circuit is synthesized, so they
/// take 8 bytes for each cell and not more.
#[derive(Debug)]
pub(crate) struct Assembly {
    columns: Vec<Column<Any>>,
    k: u32,
    /// The next cell of the cycle that each cell is in.
    mapping: Vec<Vec<u32>>,
    /// The cell that stands for the cycle that each cell is in.
    aux: Vec<Vec<u32>>,
}

/// The column and row of a cell.
fn position(cell: u32, k: u32) -> (usize, usize) {
    let cell = cell as u64;
    ((cell >> k) as usize, (cell & ((1 << k) - 1)) as usize)
}

impl Assembly {
    /// # Panics
    ///
    /// If there are more than `2^32` cells, or `n` is not a power of two.
    pub(crate) fn new(n: usize, p: &Argument) -> Self {
        assert!(n.is_power_of_two());
        let (n, columns) = (n as u64, p.columns.len() as u64);
        assert!(
            columns * n <= 1 << 32,
            "at most 2^32 cells can have copy constraints"
        );

        // Before any equality constraints are applied, every cell in the permutation is
        // in a 1-cycle; therefore mapping and aux are identical, because every cell is
        // its own distinguished element.
        let cells = || {
            (0..columns)
                .map(|i| (i * n..(i + 1) * n).map(|cell| cell as u32).collect())
                .collect()
        };
        Assembly {
            columns: p.columns.clone(),
            k: n.trailing_zeros(),
            mapping: cells(),
            aux: cells(),
        }
    }

    /// For each column, the column and row that each of its cells is mapped to.
    pub(crate) fn mapping(
        &self,
    ) -> impl Iterator<Item = impl Iterator<Item = (usize, usize)> + '_> + '_ {
        let k = self.k;
        self.mapping
            .iter()
            .map(move |column| column.iter().map(move |cell| position(*cell, k)))
    }

    fn next(&self, cell: u32) -> u32 {
        let (column, row) = position(cell, self.k);
        self.mapping[column][row]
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

        // Merge the shorter cycle into the longer one. Following both at once finds it
        // in as many steps as it has cells, without a table of sizes.
        let (mut left, mut right) = (left_cycle, right_cycle);
        loop {
            right = self.next(right);
            if right == right_cycle {
                break;
            }
            left = self.next(left);
            if left == left_cycle {
                std::mem::swap(&mut left_cycle, &mut right_cycle);
                break;
            }
        }
        let mut i = right_cycle;
        loop {
            let (column, row) = position(i, self.k);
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
        let (mapping, k) = (self.mapping, self.k);
        // The rest of the assembly is only needed to build the mapping.
        drop(self.aux);

        // Any power of omega below n is the product of one from each of these tables,
        // which are far smaller than one of all n.
        let half = k / 2;
        let powers = |base: F, count: usize| -> Vec<F> {
            iter::successors(Some(F::ONE), |power| Some(*power * base))
                .take(count)
                .collect()
        };
        let omega = domain.get_omega();
        let low_powers = powers(omega, 1 << half);
        let high_powers = powers(omega.pow_vartime([1 << half]), 1 << (k - half));
        // Compute [\delta^0, \delta^1, ..., \delta^m]
        let deltas = powers(F::DELTA, mapping.len());

        mapping.into_iter().map(move |mapping| {
            let mut poly = domain.empty_lagrange();
            parallelize(&mut poly, |poly, start| {
                for (value, cell) in poly.iter_mut().zip(&mapping[start..]) {
                    let (i, j) = position(*cell, k);
                    let (high, low) = (j >> half, j & ((1 << half) - 1));
                    *value = deltas[i] * high_powers[high] * low_powers[low];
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
            permutations.push(poly::Column::store_copy(&permutation_poly, scratch)?);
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

#[cfg(test)]
mod tests {
    use group::ff::{Field, PrimeField};
    use pasta_curves::Fp;
    use rand_core::{OsRng, RngCore};

    use super::{position, Argument, Assembly};
    use crate::{
        plonk::{Advice, Any, Column},
        poly::EvaluationDomain,
    };

    const K: u32 = 5;
    const COLUMNS: usize = 3;

    /// An assembly after `copies` random copy constraints, and the constraints.
    fn random(copies: usize) -> (Assembly, Vec<[(usize, usize); 2]>) {
        let columns: Vec<Column<Any>> = (0..COLUMNS)
            .map(|i| Column::new(i, Advice).into())
            .collect();
        let argument = Argument {
            columns: columns.clone(),
        };
        let mut assembly = Assembly::new(1 << K, &argument);
        let cell = || position(OsRng.next_u32() % ((COLUMNS as u32) << K), K);
        let copies: Vec<_> = (0..copies).map(|_| [cell(), cell()]).collect();
        for [left, right] in &copies {
            assembly
                .copy(columns[left.0], left.1, columns[right.0], right.1)
                .unwrap();
        }
        (assembly, copies)
    }

    #[test]
    fn cycles_are_the_sets_of_equal_cells() {
        for copies in [0, 1, 10, 50, 100, 400] {
            let (assembly, copies) = random(copies);

            // The sets and the swaps, done the slow way.
            let index = |(column, row): (usize, usize)| (column << K) + row;
            let cells = COLUMNS << K;
            let mut set: Vec<usize> = (0..cells).collect();
            let mut next = set.clone();
            for [left, right] in copies {
                let (left, right) = (index(left), index(right));
                let (kept, merged) = (set[left], set[right]);
                if kept != merged {
                    set.iter_mut()
                        .filter(|s| **s == merged)
                        .for_each(|s| *s = kept);
                    next.swap(left, right);
                }
            }

            let mapping: Vec<usize> = assembly.mapping().flatten().map(index).collect();
            assert_eq!(mapping, next);
            let aux: Vec<u32> = assembly.aux.concat();
            for a in 0..cells {
                for b in 0..cells {
                    assert_eq!(aux[a] == aux[b], set[a] == set[b]);
                }
            }
        }
    }

    #[test]
    fn polynomials_follow_the_mapping() {
        let (assembly, _) = random(50);
        let domain = EvaluationDomain::<Fp>::new(3, K);
        let expected: Vec<Vec<Fp>> = assembly
            .mapping()
            .map(|column| {
                column
                    .map(|(i, j)| {
                        Fp::DELTA.pow_vartime([i as u64])
                            * domain.get_omega().pow_vartime([j as u64])
                    })
                    .collect()
            })
            .collect();
        let polys: Vec<Vec<Fp>> = assembly
            .into_polys(&domain)
            .map(|poly| poly.to_vec())
            .collect();
        assert_eq!(polys, expected);
    }
}
