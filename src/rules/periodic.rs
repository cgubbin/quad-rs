//! Fixed periodic trapezoidal levels; convergence remains caller-owned.
use super::{NodeId, NodeNesting, QuadratureNode, RuleError};
use crate::ContourMap;
use nalgebra::ComplexField;
use num_traits::{Float, FromPrimitive};

/// Phase policy for a periodic parameter interval without a duplicate endpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum PeriodicPhase<F> {
    /// A fixed physical parameter offset in [0,1), preserved under doubling.
    Fixed(F),
    /// Offset each level by half its own grid spacing; doubling is non-nested.
    HalfStep,
}

/// A fixed periodic trapezoidal rule with a power-of-two node count.
///
/// The caller guarantees periodicity and sufficient regularity of the pulled-back
/// integrand. Endpoint agreement alone is insufficient. No convergence or error
/// bound is inferred, and a phase offset does not regularise a contour pole.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicTrapezoidRule<F> {
    count: usize,
    phase: PeriodicPhase<F>,
    parent_count: Option<usize>,
}
impl<F: Float + FromPrimitive> PeriodicTrapezoidRule<F> {
    /// Prepare a power-of-two level, validating phase and parameter resolution.
    pub fn new(count: usize, phase: PeriodicPhase<F>) -> Result<Self, RuleError> {
        let n = F::from_usize(count).ok_or(RuleError::InvalidPeriodicRule)?;
        let four = F::from_u8(4).unwrap();
        if !count.is_power_of_two()
            || n > F::one() / (four * F::epsilon())
            || matches!(phase, PeriodicPhase::Fixed(p) if !p.is_finite() || p < F::zero() || p >= F::one())
        {
            return Err(RuleError::InvalidPeriodicRule);
        }
        Ok(Self {
            count,
            phase,
            parent_count: None,
        })
    }
    /// Number of nodes; the periodic endpoint is not repeated.
    pub fn point_count(&self) -> usize {
        self.count
    }
    /// Declared physical phase policy.
    pub fn phase(&self) -> PeriodicPhase<F> {
        self.phase
    }
    /// Whether doubling preserves preceding physical sample coordinates.
    pub fn nesting(&self) -> NodeNesting {
        match self.phase {
            PeriodicPhase::Fixed(_) => NodeNesting::Nested,
            PeriodicPhase::HalfStep => NodeNesting::NonNested,
        }
    }
    /// Double the node count; rejects overflow or unresolved parameter spacing.
    pub fn refined(&self) -> Result<Self, RuleError> {
        let n = self
            .count
            .checked_mul(2)
            .ok_or(RuleError::InvalidPeriodicRule)?;
        let mut rule = Self::new(n, self.phase)?;
        rule.parent_count = Some(self.count);
        Ok(rule)
    }
    /// Index of a reusable sample in the immediately preceding level.
    ///
    /// Only levels returned by `refined` report reuse. The map context must be
    /// unchanged. Old function values may be reused, but weights must be updated.
    pub fn reused_index(&self, index: usize) -> Option<usize> {
        if self.parent_count.is_some()
            && index < self.count
            && index.is_multiple_of(2)
            && matches!(self.phase, PeriodicPhase::Fixed(_))
        {
            Some(index / 2)
        } else {
            None
        }
    }
    /// Stream physical nodes and weights `z'(t)/N`, without evaluating a function.
    ///
    /// Node IDs are scoped to this level and map. Use `reused_index`, not ID
    /// equality, to relate refined levels. The map must be deterministic.
    pub fn nodes<'a, P>(
        &'a self,
        map: &'a P,
    ) -> impl ExactSizeIterator<Item = Result<QuadratureNode<P::Input, F>, RuleError>> + 'a
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        let n = F::from_usize(self.count).unwrap();
        (0..self.count).map(move |j| {
            let j_real = F::from_usize(j).unwrap();
            let t = match self.phase {
                PeriodicPhase::Fixed(p) => (p + j_real / n).fract(),
                PeriodicPhase::HalfStep => (j_real + F::one() / (F::one() + F::one())) / n,
            };
            let point = map.point(t);
            let derivative = map.derivative(t);
            let weight = derivative * P::Input::from_real(F::one() / n);
            let finite =
                |x: P::Input| Float::is_finite(x.real()) && Float::is_finite(x.imaginary());
            if !finite(point) || !finite(derivative) || !finite(weight) {
                Err(RuleError::NonFiniteMapping { node_index: j })
            } else {
                Ok(QuadratureNode {
                    id: NodeId(j),
                    parameter: t,
                    point,
                    weight,
                    embedded_weight: None,
                })
            }
        })
    }
}
