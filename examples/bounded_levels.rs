//! Ordered, caller-owned batching and bounded reuse.
use quad_rs::{
    ErrorNorm, EvaluationCache, EvaluationLimits, EvaluationStop, LineSegment, RefinementRule,
    SimpsonRule, evaluate_levels,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let rule = RefinementRule::Simpson(SimpsonRule::new(2)?);
    let limits = EvaluationLimits {
        max_evaluations: 20,
        max_levels: 8,
        batch_size: 4,
        cache: EvaluationCache::Values { max_values: 100 },
        error_norm: ErrorNorm::Max,
        tolerance: None,
    };
    let result = evaluate_levels(&map, rule, limits, |xs| {
        Ok::<_, std::convert::Infallible>(xs.iter().map(|&x| x * x).collect())
    })?;
    assert_eq!(result.stop, EvaluationStop::EvaluationBudget);
    assert_eq!(result.evaluations, 17);
    assert!((result.estimate.unwrap() - 1.0 / 3.0).abs() < 1e-14);
    println!(
        "estimate={:?}, difference={:?}, requests={}, complete_levels={}, stop={:?}",
        result.estimate,
        result.level_difference,
        result.evaluations,
        result.completed_levels,
        result.stop
    );
    // A small difference is not a general error bound or a convergence certificate.
    Ok(())
}
