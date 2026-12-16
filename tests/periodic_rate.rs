use quad_rs::{PeriodicLevelEvidence, fit_periodic_rate};
#[test]
fn fits_exponential_in_node_count() {
    let data: Vec<_> = [8, 16, 32, 64]
        .into_iter()
        .map(|n| PeriodicLevelEvidence {
            points: n,
            difference: 3.0 * (-0.2 * (n as f64 / 2.0)).exp(),
            magnitude: 1.0,
        })
        .collect();
    let fit = fit_periodic_rate(&data).unwrap();
    assert!((fit.decay_per_node - 0.2).abs() < 1e-14);
    assert!(fit.log_residual < 1e-14);
    let expected = data.last().unwrap().difference * (-6.4f64).exp() / (1.0 - (-6.4f64).exp());
    assert!((fit.extrapolated_error - expected).abs() < 1e-14);
}
#[test]
fn rejects_roundoff_aliasing_and_invalid_history() {
    let mut data: Vec<_> = [8, 16, 32]
        .into_iter()
        .map(|n| PeriodicLevelEvidence {
            points: n,
            difference: 0.5f64.powi(n as i32 / 2),
            magnitude: 1.0,
        })
        .collect();
    assert!(fit_periodic_rate(&data).is_some());
    data[2].difference = 1e-16;
    assert!(fit_periodic_rate(&data).is_none());
    data[2].difference = 0.0;
    assert!(fit_periodic_rate(&data).is_none());
    data[2].difference = f64::NAN;
    assert!(fit_periodic_rate(&data).is_none());
    data[2].difference = 1.0;
    data[2].points = 64;
    assert!(fit_periodic_rate(&data).is_none());
    assert!(fit_periodic_rate(&data[..2]).is_none());
}
#[test]
fn unrepresentable_extrapolation_is_unavailable() {
    let data: Vec<_> = [(8, 1e300), (16, 1.0), (32, 1e-300)]
        .into_iter()
        .map(|(points, difference)| PeriodicLevelEvidence {
            points,
            difference,
            magnitude: 0.0f64,
        })
        .collect();
    assert!(fit_periodic_rate(&data).is_none());
}
