//! Fixed quadrature rules, independent of adaptive stopping and integrand evaluation.

use crate::{ContourMap, core::GaussKronrod};
use nalgebra::ComplexField;
use num_traits::{Float, FromPrimitive};

/// An opaque node identity, scoped to one prepared-rule and map context.
///
/// Do not use identities from unrelated map contexts as global cache keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NodeId(usize);

/// Whether the declared refinement relation retains the preceding node set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NodeNesting {
    /// Interval bisection does not retain the preceding rule's nodes.
    NonNested,
    /// A supported refinement retains the preceding node set.
    Nested,
}

/// A physical quadrature node. Weights already contain the map derivative.
#[derive(Clone, Copy, Debug)]
pub struct QuadratureNode<I, F> {
    id: NodeId,
    parameter: F,
    point: I,
    weight: I,
    embedded_weight: Option<I>,
}
impl<I: Copy, F: Copy> QuadratureNode<I, F> {
    /// Identity within this rule application.
    #[inline]
    pub fn id(&self) -> NodeId {
        self.id
    }
    /// Parameter on the map's unit interval.
    #[inline]
    pub fn parameter(&self) -> F {
        self.parameter
    }
    /// Physical input coordinate.
    #[inline]
    pub fn point(&self) -> I {
        self.point
    }
    /// Kronrod weight, including the map derivative exactly once.
    #[inline]
    pub fn weight(&self) -> I {
        self.weight
    }
    /// Embedded Gauss weight, when this node belongs to the Gauss rule.
    #[inline]
    pub fn embedded_weight(&self) -> Option<I> {
        self.embedded_weight
    }
}

/// Owned metadata for one fixed-rule application; it stores no integrand values.
#[derive(Clone, Debug)]
pub struct QuadratureLevel<I, F> {
    nodes: Vec<QuadratureNode<I, F>>,
}
impl<I, F> QuadratureLevel<I, F> {
    /// Nodes in centre-then-left/right-pair evaluation order.
    pub fn nodes(&self) -> &[QuadratureNode<I, F>] {
        &self.nodes
    }
    /// Nesting under interval bisection for this fixed Gauss–Kronrod level.
    #[inline]
    pub fn nesting(&self) -> NodeNesting {
        NodeNesting::NonNested
    }
}

/// Invalid geometric data from a caller-supplied map.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RuleError {
    /// Invalid smooth periodic map geometry.
    #[error("invalid periodic map centre, axes, radius or rotation")]
    InvalidPeriodicMap,
    /// Invalid nested-rule interval count or unresolved parameter spacing.
    #[error("invalid nested-rule interval count or parameter resolution")]
    InvalidNestedRule,
    /// Invalid periodic node count, phase, or unresolved parameter spacing.
    #[error("invalid periodic node count, phase, or parameter resolution")]
    InvalidPeriodicRule,
    /// The indicated node has a nonfinite point, derivative or physical weight.
    #[error("nonfinite contour mapping at quadrature node {node_index}")]
    NonFiniteMapping { node_index: usize },
}

/// Prepared default 10/21 Gauss–Kronrod coefficients, without adaptive policy.
///
/// Construct once and apply to multiple maps. Only the validated default rule is
/// exposed here; this does not qualify arbitrary generated orders. Interval
/// bisection is non-nested. Node identities must not be reused across map contexts.
#[derive(Clone, Debug)]
pub struct GaussKronrodRule<F> {
    xgk: Vec<F>,
    wg: Vec<F>,
    wgk: Vec<F>,
}
impl<F: Float + FromPrimitive> Default for GaussKronrodRule<F> {
    fn default() -> Self {
        // Reuse the existing coefficient source; no second generator or table.
        let rule = GaussKronrod::<F>::default();
        Self {
            xgk: rule.xgk,
            wg: rule.wg,
            wgk: rule.wgk,
        }
    }
}
impl<F> GaussKronrodRule<F> {
    /// Number of physical nodes in the default rule.
    #[inline]
    pub fn point_count(&self) -> usize {
        2 * self.xgk.len() - 1
    }
    /// Interval bisection does not reuse this node set.
    #[inline]
    pub fn nesting(&self) -> NodeNesting {
        NodeNesting::NonNested
    }
}
impl<F: Float + FromPrimitive> GaussKronrodRule<F> {
    /// Stream physical nodes without allocating a level or evaluating an integrand.
    ///
    /// The two members of a pair may be mapped together; at most one pending
    /// node is retained in the iterator, without heap storage.
    ///
    /// The map and its derivative must be deterministic, consistent and finite.
    /// A zero derivative is allowed for a fixed rule, including stationary points;
    /// this does not change the adaptive driver's degenerate-piece restrictions.
    pub fn nodes<'a, P>(
        &'a self,
        map: &'a P,
    ) -> impl ExactSizeIterator<Item = Result<QuadratureNode<P::Input, F>, RuleError>> + 'a
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        RuleNodes {
            view: GaussKronrodView::new(&self.xgk, &self.wg, &self.wgk),
            map,
            index: 0,
            count: self.point_count(),
            pending: None,
        }
    }

    /// Collect one level's O(N) metadata. Integrand values remain caller-owned.
    pub fn level<P>(&self, map: &P) -> Result<QuadratureLevel<P::Input, F>, RuleError>
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        let mut nodes = Vec::with_capacity(self.point_count());
        for node in self.nodes(map) {
            nodes.push(node?);
        }
        Ok(QuadratureLevel { nodes })
    }
}

/// Borrowed coefficients used by both the public rule and the adaptive driver.
#[derive(Clone, Copy)]
pub(crate) struct GaussKronrodView<'a, F> {
    xgk: &'a [F],
    wg: &'a [F],
    wgk: &'a [F],
}
pub(crate) struct MappedNode<I, F> {
    pub(crate) node: QuadratureNode<I, F>,
    pub(crate) jacobian: I,
}
impl<'a, F: Float + FromPrimitive> GaussKronrodView<'a, F> {
    pub(crate) fn new(xgk: &'a [F], wg: &'a [F], wgk: &'a [F]) -> Self {
        Self { xgk, wg, wgk }
    }
    // Preserve the adaptive hot path: specialised centre/pair mapping avoids
    // indexed-node dispatch while retaining identical arithmetic and sample order.
    #[inline(always)]
    pub(crate) fn center<P>(&self, map: &P) -> MappedNode<P::Input, F>
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        let half = F::one() / (F::one() + F::one());
        let n = self.xgk.len();
        let point = map.point(half);
        let jacobian = map.derivative(half);
        let weight = jacobian * (P::Input::from_real(self.wgk[n - 1]) * P::Input::from_real(half));
        let embedded_weight = if n.is_multiple_of(2) {
            Some(jacobian * P::Input::from_real(self.wg[n / 2 - 1] * half))
        } else {
            None
        };
        MappedNode {
            node: QuadratureNode {
                id: NodeId(0),
                parameter: half,
                point,
                weight,
                embedded_weight,
            },
            jacobian,
        }
    }
    #[inline(always)]
    pub(crate) fn pair<P>(
        &self,
        map: &P,
        j: usize,
    ) -> (MappedNode<P::Input, F>, MappedNode<P::Input, F>)
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        let half = F::one() / (F::one() + F::one());
        let tl = (F::one() - self.xgk[j]) * half;
        let tr = (F::one() + self.xgk[j]) * half;
        let pl = map.point(tl);
        let pr = map.point(tr);
        let jl = map.derivative(tl);
        let jr = map.derivative(tr);
        let wk = self.wgk[j];
        let wl = jl * P::Input::from_real(wk * half);
        let wr = jr * P::Input::from_real(wk * half);
        let (gl, gr) = if j % 2 == 1 {
            let wg = self.wg[j / 2];
            (
                Some(jl * P::Input::from_real(wg * half)),
                Some(jr * P::Input::from_real(wg * half)),
            )
        } else {
            (None, None)
        };
        (
            MappedNode {
                node: QuadratureNode {
                    id: NodeId(2 * j + 1),
                    parameter: tl,
                    point: pl,
                    weight: wl,
                    embedded_weight: gl,
                },
                jacobian: jl,
            },
            MappedNode {
                node: QuadratureNode {
                    id: NodeId(2 * j + 2),
                    parameter: tr,
                    point: pr,
                    weight: wr,
                    embedded_weight: gr,
                },
                jacobian: jr,
            },
        )
    }
}

struct RuleNodes<'a, P: ContourMap<Float = F>, F> {
    view: GaussKronrodView<'a, F>,
    map: &'a P,
    index: usize,
    count: usize,
    pending: Option<MappedNode<P::Input, F>>,
}
impl<P, F> Iterator for RuleNodes<'_, P, F>
where
    F: Float + FromPrimitive,
    P: ContourMap<Float = F>,
    P::Input: ComplexField<RealField = F> + Copy,
{
    type Item = Result<QuadratureNode<P::Input, F>, RuleError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.index == self.count {
            return None;
        }
        let index = self.index;
        self.index += 1;
        let mapped = if index == 0 {
            self.view.center(self.map)
        } else if let Some(right) = self.pending.take() {
            right
        } else {
            let (left, right) = self.view.pair(self.map, (index - 1) / 2);
            self.pending = Some(right);
            left
        };
        let node = mapped.node;
        let finite = |x: P::Input| Float::is_finite(x.real()) && Float::is_finite(x.imaginary());
        Some(
            if !finite(node.point)
                || !finite(mapped.jacobian)
                || !finite(node.weight)
                || node.embedded_weight.is_some_and(|w| !finite(w))
            {
                Err(RuleError::NonFiniteMapping { node_index: index })
            } else {
                Ok(node)
            },
        )
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.count - self.index;
        (n, Some(n))
    }
}
impl<P, F> ExactSizeIterator for RuleNodes<'_, P, F>
where
    F: Float + FromPrimitive,
    P: ContourMap<Float = F>,
    P::Input: ComplexField<RealField = F> + Copy,
{
}

mod periodic;
pub use periodic::{PeriodicPhase, PeriodicTrapezoidRule};
mod nested;
pub use nested::SimpsonRule;
mod evaluate;
pub use evaluate::{
    BatchEvaluationError, EvaluationCache, EvaluationFailure, EvaluationLimits, EvaluationReport,
    EvaluationStop, EvaluationTolerance, RefinementRule, evaluate_levels,
};
mod maps;
pub use maps::{Circle, Ellipse};
mod rate;
pub use rate::{GeometricRate, PeriodicLevelEvidence, fit_periodic_rate};
