//! Ordered bounded evaluation of nested fixed levels.
use super::{PeriodicTrapezoidRule, QuadratureNode, RuleError, SimpsonRule};
use crate::{ContourMap, ErrorNorm, IntegrableFloat, IntegrationOutput};
use nalgebra::ComplexField;
use num_traits::{Float, FromPrimitive};

/// Supported reference rules for the opt-in bounded evaluation path.
#[derive(Clone, Copy, Debug)]
pub enum RefinementRule<F> {
    /// Composite Simpson, including endpoints.
    Simpson(SimpsonRule<F>),
    /// Periodic trapezoid, without a duplicated endpoint.
    Periodic(PeriodicTrapezoidRule<F>),
}
impl<F: Float + FromPrimitive> RefinementRule<F> {
    fn count(&self) -> usize {
        match self {
            Self::Simpson(r) => r.point_count(),
            Self::Periodic(r) => r.point_count(),
        }
    }
    fn refined(&self) -> Result<Self, RuleError> {
        match self {
            Self::Simpson(r) => r.refined().map(Self::Simpson),
            Self::Periodic(r) => r.refined().map(Self::Periodic),
        }
    }
    fn reused(&self, i: usize) -> Option<usize> {
        match self {
            Self::Simpson(r) => r.reused_index(i),
            Self::Periodic(r) => r.reused_index(i),
        }
    }
    fn nodes<'a, P>(
        &'a self,
        map: &'a P,
    ) -> Box<dyn Iterator<Item = Result<QuadratureNode<P::Input, F>, RuleError>> + 'a>
    where
        P: ContourMap<Float = F>,
        P::Input: ComplexField<RealField = F> + Copy,
    {
        match self {
            Self::Simpson(r) => Box::new(r.nodes(map)),
            Self::Periodic(r) => Box::new(r.nodes(map)),
        }
    }
}
/// Per-call cache policy. Values require a deterministic, unchanged callback.
#[derive(Clone, Copy, Debug)]
pub enum EvaluationCache {
    /// Re-evaluate every node; retain no sample outputs between levels.
    None,
    /// Retain at most this many outputs in any complete cached level.
    /// Previous/current level slots and one callback chunk may coexist in memory.
    Values { max_values: usize },
}
/// An optional successive-level error-indicator stopping criterion.
#[derive(Clone, Copy, Debug)]
pub struct EvaluationTolerance<F> {
    pub absolute: F,
    pub relative: F,
    /// Required consecutive accepted indicators; must be positive.
    pub consecutive: usize,
}
/// Explicit limits; tolerance stopping is opt-in.
#[derive(Clone, Copy, Debug)]
pub struct EvaluationLimits<F = f64> {
    /// Maximum number of requested point evaluations, including failed batches.
    pub max_evaluations: usize,
    /// Maximum number of complete levels to construct.
    pub max_levels: usize,
    /// Maximum requested points in one ordered callback invocation; must be positive.
    pub batch_size: usize,
    /// Opt-in bounded, integration-local output reuse.
    pub cache: EvaluationCache,
    /// Reduction for successive-level differences, which are indicators, not bounds.
    pub error_norm: ErrorNorm,
    /// Optional empirical stopping criterion; not a rigorous error guarantee.
    pub tolerance: Option<EvaluationTolerance<F>>,
}
/// Why bounded evaluation stopped; none of these is a convergence certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvaluationStop {
    LevelLimit,
    /// An empirical indicator met the requested criterion, not a proof of accuracy.
    ToleranceIndicator,
    EvaluationBudget,
    CacheLimit,
    /// Evaluation failed; inspect the accompanying error.
    Failure,
}
/// Last complete estimate, with actual requests and explicit incomplete evidence.
#[derive(Clone, Debug)]
pub struct EvaluationReport<O, F> {
    pub estimate: Option<O>,
    /// Unscaled norm of the last two complete estimates' difference.
    pub level_difference: Option<F>,
    /// Simpson difference/15, or raw periodic difference; smoothness-dependent.
    pub error_indicator: Option<F>,
    /// Complete-level differences for optional diagnostics; excludes initial level.
    pub level_history: Vec<super::PeriodicLevelEvidence<F>>,
    pub evaluations: usize,
    pub completed_levels: usize,
    pub last_level_points: usize,
    pub stop: EvaluationStop,
}
/// Explicit mapping, callback and numerical failures.
#[derive(Debug, PartialEq)]
pub enum BatchEvaluationError<E> {
    InvalidLimits,
    /// Samples disappeared catastrophically under refinement; indicator is unresolved.
    UnresolvedRefinement,
    Rule(RuleError),
    Callback(E),
    WrongBatchLength {
        expected: usize,
        actual: usize,
    },
    NonFinite {
        node_index: usize,
    },
}
/// A failure preserves the last complete estimate, never a partial-level estimate.
#[derive(Debug)]
pub struct EvaluationFailure<E, O, F> {
    pub error: BatchEvaluationError<E>,
    pub report: EvaluationReport<O, F>,
}

/// Evaluate prescribed nested levels using ordered, fallible callback batches.
///
/// The callback returns one output per supplied point in the SAME order. It may
/// parallelise internally, but must restore order before returning. Accumulation
/// is always in full-level node order, independent of chunk size or caching.
/// Budgets are checked before requesting an entire new level's increment. There
/// is no global cache, thread pool, tolerance relaxation or convergence certificate.
/// All profiles/output shapes must be mutually compatible under IntegrationOutput.
pub fn evaluate_levels<P, F, O, E, B>(
    map: &P,
    mut rule: RefinementRule<F>,
    limits: EvaluationLimits<F>,
    mut batch: B,
) -> Result<EvaluationReport<O, F>, EvaluationFailure<E, O, F>>
where
    F: IntegrableFloat,
    P: ContourMap<Float = F>,
    P::Input: ComplexField<RealField = F> + Copy,
    O: IntegrationOutput<P::Input, Float = F>,
    B: FnMut(&[P::Input]) -> Result<Vec<O>, E>,
{
    let mut report = EvaluationReport {
        estimate: None,
        level_difference: None,
        error_indicator: None,
        level_history: Vec::new(),
        evaluations: 0,
        completed_levels: 0,
        last_level_points: 0,
        stop: EvaluationStop::LevelLimit,
    };
    macro_rules! fail {
        ($error:expr) => {{
            report.stop = EvaluationStop::Failure;
            return Err(EvaluationFailure {
                error: $error,
                report,
            });
        }};
    }
    if limits.batch_size == 0 || limits.max_levels == 0 {
        fail!(BatchEvaluationError::InvalidLimits);
    }
    if limits.tolerance.is_some_and(|t| {
        !Float::is_finite(t.absolute)
            || !Float::is_finite(t.relative)
            || t.absolute < F::zero()
            || t.relative < F::zero()
            || t.consecutive == 0
    }) {
        fail!(BatchEvaluationError::InvalidLimits);
    }
    let mut accepted = 0;
    let cache_limit = match limits.cache {
        EvaluationCache::None => None,
        EvaluationCache::Values { max_values } => Some(max_values),
    };
    let mut old: Vec<Option<O>> = Vec::new();
    for level in 0..limits.max_levels {
        let count = rule.count();
        if cache_limit.is_some_and(|n| count > n) {
            report.stop = EvaluationStop::CacheLimit;
            return Ok(report);
        }
        let reused = if old.is_empty() {
            0
        } else {
            (0..count).filter(|&i| rule.reused(i).is_some()).count()
        };
        let needed = count - reused;
        if needed > limits.max_evaluations.saturating_sub(report.evaluations) {
            report.stop = EvaluationStop::EvaluationBudget;
            return Ok(report);
        }
        let mut next: Vec<Option<O>> = if cache_limit.is_some() {
            (0..count).map(|_| None).collect()
        } else {
            Vec::new()
        };
        let mut total: Option<O> = None;
        let mut sampled_scale = F::zero();
        let mut nodes = rule.nodes(map).enumerate();
        let size = limits.batch_size.min(count);
        let mut chunk = Vec::with_capacity(size);
        let mut points = Vec::with_capacity(size);
        loop {
            chunk.clear();
            points.clear();
            for _ in 0..size {
                let Some((i, node)) = nodes.next() else { break };
                let node = match node {
                    Ok(n) => n,
                    Err(e) => fail!(BatchEvaluationError::Rule(e)),
                };
                let previous = if old.is_empty() { None } else { rule.reused(i) };
                if previous.is_none() {
                    points.push(node.point());
                }
                chunk.push((i, node.weight(), previous));
            }
            if chunk.is_empty() {
                break;
            }
            let values = if points.is_empty() {
                Vec::new()
            } else {
                report.evaluations += points.len();
                match batch(&points) {
                    Ok(v) => v,
                    Err(e) => fail!(BatchEvaluationError::Callback(e)),
                }
            };
            if values.len() != points.len() {
                fail!(BatchEvaluationError::WrongBatchLength {
                    expected: points.len(),
                    actual: values.len()
                });
            }
            let mut values = values.into_iter();
            for &(i, weight, previous) in &chunk {
                let value = if let Some(j) = previous {
                    old[j].take().expect("qualified nested parent index")
                } else {
                    values.next().expect("validated batch cardinality")
                };
                if !value.is_finite() {
                    fail!(BatchEvaluationError::NonFinite { node_index: i });
                }
                sampled_scale += value.reduce_error(limits.error_norm) * weight.modulus();
                if !Float::is_finite(sampled_scale) {
                    fail!(BatchEvaluationError::NonFinite { node_index: i });
                }
                if let Some(sum) = &mut total {
                    sum.accumulate_scaled(&value, &weight);
                } else {
                    total = Some(value.mul_scalar(&weight));
                }
                if !total.as_ref().unwrap().is_finite() {
                    fail!(BatchEvaluationError::NonFinite { node_index: i });
                }
                if cache_limit.is_some() {
                    next[i] = Some(value);
                }
            }
        }
        drop(nodes);
        let total = total.expect("nonempty validated rule");
        let difference = report
            .estimate
            .as_ref()
            .map(|p| total.difference_error(p, limits.error_norm));
        if difference.is_some_and(|d| !Float::is_finite(d)) {
            fail!(BatchEvaluationError::NonFinite {
                node_index: count - 1
            });
        }
        let indicator = difference.map(|d| match rule {
            RefinementRule::Simpson(_) => d / F::from_u8(15).unwrap(),
            RefinementRule::Periodic(_) => d,
        });
        if let Some(previous) = &report.estimate {
            let parent = previous.reduce_error(limits.error_norm);
            if parent > F::zero()
                && sampled_scale <= F::from_u8(50).unwrap() * <F as Float>::epsilon() * parent
            {
                fail!(BatchEvaluationError::UnresolvedRefinement);
            }
        }
        let stop_tolerance = if let (Some(t), Some(e)) = (limits.tolerance, indicator) {
            let threshold = Float::max(
                t.absolute,
                t.relative * total.reduce_error(limits.error_norm),
            );
            if e <= threshold {
                accepted += 1;
            } else {
                accepted = 0;
            }
            accepted >= t.consecutive
        } else {
            false
        };
        if let Some(d) = difference {
            report.level_history.push(super::PeriodicLevelEvidence {
                points: count,
                difference: d,
                // Cancellation can make the integral norm tiny while sample rounding remains large.
                magnitude: Float::max(sampled_scale, total.reduce_error(limits.error_norm)),
            });
        }
        report.error_indicator = indicator;
        report.estimate = Some(total);
        report.level_difference = difference;
        report.completed_levels += 1;
        report.last_level_points = count;
        old = next;
        if stop_tolerance {
            report.stop = EvaluationStop::ToleranceIndicator;
            return Ok(report);
        }
        if level + 1 < limits.max_levels {
            rule = match rule.refined() {
                Ok(r) => r,
                Err(e) => fail!(BatchEvaluationError::Rule(e)),
            };
        }
    }
    Ok(report)
}

impl<E: std::fmt::Debug> std::fmt::Display for BatchEvaluationError<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl<E: std::fmt::Debug> std::error::Error for BatchEvaluationError<E> {}
impl<E: std::fmt::Debug, O: std::fmt::Debug, F: std::fmt::Debug> std::fmt::Display
    for EvaluationFailure<E, O, F>
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "quadrature evaluation failed: {}", self.error)
    }
}
impl<E: std::fmt::Debug, O: std::fmt::Debug, F: std::fmt::Debug> std::error::Error
    for EvaluationFailure<E, O, F>
{
}
