//! Empirical exponential decay diagnostics, not error bounds.
use num_traits::{Float, FromPrimitive};

/// Evidence for a periodic level and its immediately preceding half-sized level.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicLevelEvidence<F> {
    /// Current node count.
    pub points: usize,
    /// Norm of the difference of consecutive complete estimates.
    pub difference: F,
    /// Weighted sample magnitude scale, used to reject roundoff-dominated data.
    pub magnitude: F,
}
/// A local exponential fit to periodic successive-level differences.
#[derive(Clone, Copy, Debug)]
pub struct GeometricRate<F> {
    /// Empirical decay coefficient a for errors proportional to exp(-a N).
    pub decay_per_node: F,
    /// RMS logarithmic residual of the fit, not a statistical confidence interval.
    pub log_residual: F,
    /// Extrapolated current error under the fitted single-exponential assumption.
    pub extrapolated_error: F,
    /// Number of differences used.
    pub levels: usize,
}
/// Fit differences against the coarse node counts, not the refinement index.
///
/// Requires at least three positive, finite, above-roundoff differences from
/// exactly doubled levels. Returns None for unresolved/nondecaying data. A fit
/// does not establish analyticity, exclude aliasing or bound the integral error.
pub fn fit_periodic_rate<F: Float + FromPrimitive>(
    levels: &[PeriodicLevelEvidence<F>],
) -> Option<GeometricRate<F>> {
    if levels.len() < 3 {
        return None;
    }
    let last = levels.last()?;
    let half = F::from_f64(0.5)?;
    let scale = F::from_usize(last.points)? * half;
    let guard = F::from_u8(64)? * F::epsilon();
    for (i, l) in levels.iter().enumerate() {
        if l.points < 2
            || !l.points.is_power_of_two()
            || !l.difference.is_finite()
            || l.difference <= F::zero()
            || !l.magnitude.is_finite()
            || l.magnitude < F::zero()
            || l.difference <= guard * l.magnitude
            || (i > 0 && levels[i - 1].points.checked_mul(2) != Some(l.points))
        {
            return None;
        }
    }
    let count = F::from_usize(levels.len())?;
    let log_origin = levels[0].difference.ln();
    let (mut mx, mut my) = (F::zero(), F::zero());
    for l in levels {
        mx = mx + F::from_usize(l.points)? * half / scale;
        my = my + (l.difference.ln() - log_origin);
    }
    mx = mx / count;
    my = my / count;
    let (mut xx, mut xy) = (F::zero(), F::zero());
    for l in levels {
        let x = F::from_usize(l.points)? * half / scale - mx;
        let y = l.difference.ln() - log_origin - my;
        xx = xx + x * x;
        xy = xy + x * y;
    }
    if xx <= F::zero() {
        return None;
    }
    let slope = xy / xx;
    let decay = -slope / scale;
    if !decay.is_finite() || decay <= F::zero() {
        return None;
    }
    let mut residual = F::zero();
    for l in levels {
        let x = F::from_usize(l.points)? * half / scale;
        let r = l.difference.ln() - log_origin - (my + slope * (x - mx));
        residual = residual + r * r;
    }
    let ratio = (-decay * scale).exp();
    let error = last.difference * ratio / (F::one() - ratio);
    let residual = (residual / count).sqrt();
    if !error.is_finite() || error <= F::zero() || !residual.is_finite() {
        return None;
    }
    Some(GeometricRate {
        decay_per_node: decay,
        log_residual: residual,
        extrapolated_error: error,
        levels: levels.len(),
    })
}
