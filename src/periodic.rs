//! Explicit opt-in smooth periodic integration.
use crate::{
    ComplexScalar, Contour, ContourMap, EvaluationCache, EvaluationLimits, EvaluationStop,
    EvaluationTolerance, FallibleIntegrable, GeometricRate, IntegrableFloat, IntegrationOutput,
    IntegrationResult, IntegratorConfig, IntegratorError, PeriodicLevelEvidence, PeriodicPhase,
    PeriodicTrapezoidRule, RefinementRule, evaluate_levels, fit_periodic_rate,
};
use std::time::Instant;
use trellis_runner::{RunSummary, Termination};

/// Options specific to smooth periodic integration.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicOptions<F> {
    pub initial_points: usize,
    pub maximum_points: usize,
    pub phase: PeriodicPhase<F>,
    /// Number of latest reliable differences used for the empirical rate fit.
    pub rate_window: usize,
    /// Periodic indicator checks; independent of the Gauss–Kronrod tolerance window.
    pub consecutive_checks: usize,
}
impl<F: num_traits::Float> Default for PeriodicOptions<F> {
    fn default() -> Self {
        Self {
            initial_points: 16,
            maximum_points: 4096,
            phase: PeriodicPhase::Fixed(F::zero()),
            rate_window: 3,
            consecutive_checks: 2,
        }
    }
}
/// Explicitly selects smooth periodic integration through complex entrypoints.
///
/// The caller guarantees periodicity and appropriate regularity. The map is
/// owned; use shared owned data for expensive caller context.
pub struct PeriodicContour<M, F> {
    map: M,
    options: PeriodicOptions<F>,
}
impl<M, F> PeriodicContour<M, F> {
    pub fn new(map: M, options: PeriodicOptions<F>) -> Self {
        Self { map, options }
    }
}
/// Complex entrypoint input; existing piecewise contours retain their backend.
pub enum ComplexIntegrationContour<F: ComplexScalar> {
    Piecewise(Contour<F>),
    Periodic {
        map: Box<dyn ContourMap<Float = F, Input = F::Complex>>,
        options: PeriodicOptions<F>,
    },
}
impl<F: ComplexScalar> From<Contour<F>> for ComplexIntegrationContour<F> {
    fn from(contour: Contour<F>) -> Self {
        Self::Piecewise(contour)
    }
}
impl<F: ComplexScalar, M: ContourMap<Float = F, Input = F::Complex> + 'static>
    From<PeriodicContour<M, F>> for ComplexIntegrationContour<F>
{
    fn from(contour: PeriodicContour<M, F>) -> Self {
        Self::Periodic {
            map: Box::new(contour.map),
            options: contour.options,
        }
    }
}
/// Empirical periodic evidence; neither differences nor fits are error bounds.
#[derive(Clone, Debug)]
pub struct PeriodicDiagnostics<F> {
    pub levels: Vec<PeriodicLevelEvidence<F>>,
    pub rate: Option<GeometricRate<F>>,
    pub stop: EvaluationStop,
    pub last_level_points: usize,
}
struct BorrowedMap<'a, F: ComplexScalar>(&'a dyn ContourMap<Float = F, Input = F::Complex>);
impl<F: ComplexScalar> ContourMap for BorrowedMap<'_, F> {
    type Float = F;
    type Input = F::Complex;
    fn point(&self, t: F) -> Self::Input {
        self.0.point(t)
    }
    fn derivative(&self, t: F) -> Self::Input {
        self.0.derivative(t)
    }
}
pub(crate) fn integrate<F, P>(
    problem: P,
    map: Box<dyn ContourMap<Float = F, Input = F::Complex>>,
    options: PeriodicOptions<F>,
    config: IntegratorConfig<F>,
) -> Result<IntegrationResult<P::Input, P::Output, F>, IntegratorError<P::Input, P::Error>>
where
    F: IntegrableFloat + ComplexScalar,
    P: FallibleIntegrable<Float = F, Input = F::Complex>,
    P::Output: IntegrationOutput<P::Input, Float = F>,
{
    if config.store_segment_data || config.contour_deformation.is_some() {
        return Err(IntegratorError::UnsupportedPeriodicOption);
    }
    let initial = PeriodicTrapezoidRule::new(options.initial_points, options.phase)
        .map_err(IntegratorError::PeriodicRule)?;
    PeriodicTrapezoidRule::new(options.maximum_points, options.phase)
        .map_err(IntegratorError::PeriodicRule)?;
    if options.initial_points > options.maximum_points
        || options.rate_window < 3
        || options.consecutive_checks == 0
    {
        return Err(IntegratorError::PeriodicRule(
            crate::RuleError::InvalidPeriodicRule,
        ));
    }
    let max_levels = (options.maximum_points / options.initial_points).ilog2() as usize + 1;
    let limits = EvaluationLimits {
        max_evaluations: config.max_function_evaluations,
        max_levels,
        batch_size: 64,
        cache: EvaluationCache::Values {
            max_values: options.maximum_points,
        },
        error_norm: config.error_norm,
        tolerance: Some(EvaluationTolerance {
            absolute: config.absolute_tolerance,
            relative: config.relative_tolerance,
            consecutive: options.consecutive_checks,
        }),
    };
    let start = Instant::now();
    let report = evaluate_levels(
        &BorrowedMap(map.as_ref()),
        RefinementRule::Periodic(initial),
        limits,
        |points| {
            points
                .iter()
                .map(|p| problem.fallible_integrand(p))
                .collect::<Result<Vec<_>, _>>()
        },
    )
    .map_err(|failure| match failure.error {
        crate::BatchEvaluationError::Callback(e) => IntegratorError::User(e),
        e => IntegratorError::PeriodicEvaluation(e),
    })?;
    if report.stop == EvaluationStop::EvaluationBudget {
        return Err(IntegratorError::ExceededMaxFunctionEvaluations);
    }
    let estimate = report.estimate.ok_or(IntegratorError::NoSegments)?;
    let termination = if report.stop == EvaluationStop::ToleranceIndicator {
        Termination::Converged
    } else {
        Termination::ExceededMaxIterations
    };
    let error = report
        .error_indicator
        .unwrap_or_else(<F as num_traits::Float>::infinity);
    let history = report.level_history;
    let start_window = history.len().saturating_sub(options.rate_window);
    let rate = fit_periodic_rate(&history[start_window..]);
    let refinements = report.completed_levels.saturating_sub(1);
    Ok(IntegrationResult {
        integral: estimate,
        error,
        evaluations: report.evaluations,
        refinements,
        termination,
        summary: RunSummary {
            iterations: refinements,
            elapsed: start.elapsed(),
            best_measure: history
                .iter()
                .map(|level| level.difference)
                .reduce(<F as num_traits::Float>::min),
        },
        samples: None,
        periodic: Some(PeriodicDiagnostics {
            levels: history,
            rate,
            stop: report.stop,
            last_level_points: report.last_level_points,
        }),
    })
}
