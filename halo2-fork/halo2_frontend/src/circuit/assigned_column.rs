use halo2_middleware::ff::{BatchInvert, Field};

use crate::plonk::Assigned;

/// A column of [`Assigned`] cells, all zero to begin with.
///
/// A cell is one field element until a [`Assigned::Rational`] is assigned to its column,
/// and two from then on, where an `Assigned` is always more than two. Most columns never
/// see a fraction, and the witness is a large part of what a prover holds.
#[derive(Clone, Debug)]
pub(crate) struct AssignedColumn<F> {
    numerators: Vec<F>,
    /// Empty while every denominator is one.
    denominators: Vec<F>,
}

impl<F: Field> AssignedColumn<F> {
    /// Denominators inverted at once, which bounds the scratch space that takes.
    const BATCH: usize = 1 << 12;

    pub(crate) fn new(rows: usize) -> Self {
        Self {
            numerators: vec![F::ZERO; rows],
            denominators: vec![],
        }
    }

    /// Assign `value` to the cell at `row`, or return `None` if there is no such row.
    pub(crate) fn set(&mut self, row: usize, value: Assigned<F>) -> Option<()> {
        *self.numerators.get_mut(row)? = value.numerator();
        match value.denominator() {
            Some(denominator) => {
                if self.denominators.is_empty() {
                    self.denominators = vec![F::ONE; self.numerators.len()];
                }
                self.denominators[row] = denominator;
            }
            // The cell may have held a fraction before.
            None => {
                if let Some(denominator) = self.denominators.get_mut(row) {
                    *denominator = F::ONE;
                }
            }
        }
        Some(())
    }

    /// The value of every cell, with the divisions done by batched inversion. As for
    /// [`Assigned`], a zero denominator makes the cell zero.
    pub(crate) fn evaluate(mut self) -> Vec<F> {
        for (numerators, denominators) in self
            .numerators
            .chunks_mut(Self::BATCH)
            .zip(self.denominators.chunks_mut(Self::BATCH))
        {
            denominators
                .iter_mut()
                // Skipping trivial denominators reduces the size of the inversion.
                .filter(|d| **d != F::ONE)
                .batch_invert();
            for (numerator, inverse) in numerators.iter_mut().zip(denominators) {
                *numerator *= *inverse;
            }
        }
        self.numerators
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use halo2curves::pasta::Fp;

    #[test]
    fn matches_evaluating_each_cell() {
        let rows = 2 * AssignedColumn::<Fp>::BATCH + 3;
        let value = |i: usize| {
            let (a, b) = (Fp::from(i as u64 + 2), Fp::from(3 * i as u64 + 5));
            match i % 5 {
                0 => Assigned::Zero,
                1 => Assigned::Trivial(a),
                2 => Assigned::Rational(a, b),
                3 => Assigned::Rational(a, Fp::ZERO),
                _ => Assigned::Rational(a, Fp::ONE),
            }
        };
        let mut column = AssignedColumn::new(rows);
        let mut cells = vec![Assigned::Zero; rows];
        // The second pass overwrites cells with every other kind of value.
        for shift in [0, 1, 3] {
            for row in (0..rows).filter(|row| shift == 0 || row % 7 < 4) {
                cells[row] = value(row + shift);
                column.set(row, cells[row]).unwrap();
            }
        }
        assert!(column.set(rows, Assigned::Zero).is_none());

        let expected: Vec<_> = cells.iter().map(|cell| cell.evaluate()).collect();
        assert_eq!(column.evaluate(), expected);
    }

    #[test]
    fn columns_without_fractions_hold_no_denominators() {
        let mut column = AssignedColumn::new(4);
        column.set(1, Assigned::Trivial(Fp::from(7))).unwrap();
        assert!(column.denominators.is_empty());
        assert_eq!(
            column.evaluate(),
            [Fp::ZERO, Fp::from(7), Fp::ZERO, Fp::ZERO]
        );
    }
}
