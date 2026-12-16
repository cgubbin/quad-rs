//! Nested composite Simpson reference levels.
use super::{NodeId, NodeNesting, QuadratureNode, RuleError};
use crate::ContourMap;
use nalgebra::ComplexField;
use num_traits::{Float, FromPrimitive};

/// A nested composite Simpson level on a continuous unit-interval map.
///
/// This is a reference rule, not an adaptive convergence policy. Smoothness is
/// caller-owned; coarse/fine agreement cannot exclude missed narrow features.
#[derive(Clone, Copy, Debug)]
pub struct SimpsonRule<F> {
    intervals: usize,
    parent: bool,
    marker: std::marker::PhantomData<F>,
}
impl<F: Float + FromPrimitive> SimpsonRule<F> {
    /// Prepare an even power-of-two interval count (at least two).
    pub fn new(intervals: usize) -> Result<Self, RuleError> {
        let n = F::from_usize(intervals).ok_or(RuleError::InvalidNestedRule)?;
        if intervals < 2
            || !intervals.is_power_of_two()
            || n > F::one() / (F::from_u8(4).unwrap() * F::epsilon())
        {
            return Err(RuleError::InvalidNestedRule);
        }
        Ok(Self {
            intervals,
            parent: false,
            marker: std::marker::PhantomData,
        })
    }
    /// Number of intervals; endpoints are both included.
    pub fn interval_count(&self) -> usize {
        self.intervals
    }
    /// Number of nodes, including both endpoints.
    pub fn point_count(&self) -> usize {
        self.intervals + 1
    }
    /// Doubling retains all preceding sample coordinates.
    pub fn nesting(&self) -> NodeNesting {
        NodeNesting::Nested
    }
    /// Double the interval count with an explicit immediate-parent relation.
    pub fn refined(&self) -> Result<Self, RuleError> {
        let n = self
            .intervals
            .checked_mul(2)
            .ok_or(RuleError::InvalidNestedRule)?;
        let mut rule = Self::new(n)?;
        rule.parent = true;
        Ok(rule)
    }
    /// Previous-level index of an unchanged point; old weights must not be reused.
    pub fn reused_index(&self, index: usize) -> Option<usize> {
        if self.parent && index <= self.intervals && index.is_multiple_of(2) {
            Some(index / 2)
        } else {
            None
        }
    }
    /// Stream mapped nodes; embedded weights give coarse Simpson when available.
    ///
    /// For the two-interval level there is no embedded Simpson rule. For finer
    /// levels odd nodes have no embedded weight. A Simpson difference divided by
    /// 15 is only an asymptotic error indicator under suitable smoothness.
    pub fn nodes<'a, P>(
        &'a self,
        map: &'a P,
    ) -> impl ExactSizeIterator<Item = Result<QuadratureNode<P::Input, F>, RuleError>> + 'a
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        let n = self.intervals;
        let weight = move |j: usize, count: usize| {
            let c = if j == 0 || j == count {
                1
            } else if j.is_multiple_of(2) {
                2
            } else {
                4
            };
            F::from_u8(c).unwrap() / (F::from_u8(3).unwrap() * F::from_usize(count).unwrap())
        };
        (0..n + 1).map(move |j| {
            let t = F::from_usize(j).unwrap() / F::from_usize(n).unwrap();
            let point = map.point(t);
            let derivative = map.derivative(t);
            let w = derivative * P::Input::from_real(weight(j, n));
            let embedded = if n >= 4 && j.is_multiple_of(2) {
                Some(derivative * P::Input::from_real(weight(j / 2, n / 2)))
            } else {
                None
            };
            let finite =
                |x: P::Input| Float::is_finite(x.real()) && Float::is_finite(x.imaginary());
            if !finite(point)
                || !finite(derivative)
                || !finite(w)
                || embedded.is_some_and(|v| !finite(v))
            {
                Err(RuleError::NonFiniteMapping { node_index: j })
            } else {
                Ok(QuadratureNode {
                    id: NodeId(j),
                    parameter: t,
                    point,
                    weight: w,
                    embedded_weight: embedded,
                })
            }
        })
    }
}
