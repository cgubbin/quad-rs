use quad_rs::{
    BatchEvaluationError, ErrorNorm, EvaluationCache, EvaluationLimits, EvaluationStop,
    LineSegment, RefinementRule, SimpsonRule, evaluate_levels,
};
fn limits(cache: EvaluationCache) -> EvaluationLimits {
    EvaluationLimits {
        max_evaluations: 1000,
        max_levels: 4,
        batch_size: 3,
        cache,
        error_norm: ErrorNorm::Max,
        tolerance: None,
    }
}
fn rule() -> RefinementRule<f64> {
    RefinementRule::Simpson(SimpsonRule::new(2).unwrap())
}
#[test]
fn cache_chunk_and_completion_order_preserve_bits() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let mut expected = None;
    for cache in [
        EvaluationCache::None,
        EvaluationCache::Values { max_values: 100 },
    ] {
        for size in [1, 2, 3, 17, 100] {
            let mut l = limits(cache);
            l.batch_size = size;
            let r = evaluate_levels(&map, rule(), l, |points| {
                // Simulate reverse completion, then restore the required request order.
                let mut completed: Vec<_> = points
                    .iter()
                    .enumerate()
                    .rev()
                    .map(|(i, x)| (i, x.exp()))
                    .collect();
                completed.sort_by_key(|v| v.0);
                Ok::<_, ()>(completed.into_iter().map(|v| v.1).collect())
            })
            .unwrap();
            let bits = (
                r.estimate.unwrap().to_bits(),
                r.level_difference.unwrap().to_bits(),
            );
            if let Some(e) = expected {
                assert_eq!(bits, e);
            } else {
                expected = Some(bits);
            }
            assert_eq!(r.completed_levels, 4);
            assert_eq!(r.last_level_points, 17);
            assert_eq!(
                r.evaluations,
                if matches!(cache, EvaluationCache::None) {
                    34
                } else {
                    17
                }
            );
            assert_eq!(r.stop, EvaluationStop::LevelLimit);
        }
    }
}
#[test]
fn budgets_preserve_only_complete_estimates() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    for budget in 0..20 {
        let mut l = limits(EvaluationCache::Values { max_values: 100 });
        l.max_evaluations = budget;
        let mut actual = 0;
        let r = evaluate_levels(&map, rule(), l, |xs| {
            actual += xs.len();
            Ok::<_, ()>(xs.iter().map(|x| x * x).collect())
        })
        .unwrap();
        assert_eq!(r.evaluations, actual);
        assert!(actual <= budget);
        if budget < 3 {
            assert!(r.estimate.is_none());
            assert_eq!(actual, 0);
        } else {
            assert!((r.estimate.unwrap() - 1.0 / 3.0).abs() < 1e-14);
        }
        assert_eq!(
            actual,
            if budget >= 17 {
                17
            } else if budget >= 9 {
                9
            } else if budget >= 5 {
                5
            } else if budget >= 3 {
                3
            } else {
                0
            }
        );
    }
}
#[test]
fn cached_level_limit_is_explicit() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let l = limits(EvaluationCache::Values { max_values: 5 });
    let r = evaluate_levels(&map, rule(), l, |xs| Ok::<_, ()>(xs.to_vec())).unwrap();
    assert_eq!(r.stop, EvaluationStop::CacheLimit);
    assert_eq!(r.completed_levels, 2);
    assert_eq!(r.evaluations, 5);
    assert!((r.estimate.unwrap() - 0.5).abs() < 1e-14);
}
#[test]
fn wrong_length_nonfinite_and_callback_errors_keep_last_complete_level() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    for kind in 0..3 {
        let mut calls = 0;
        let f = evaluate_levels(
            &map,
            rule(),
            limits(EvaluationCache::Values { max_values: 100 }),
            |xs| {
                calls += 1;
                if calls == 1 {
                    return Ok(xs.to_vec());
                }
                match kind {
                    0 => Ok(vec![]),
                    1 => Ok(vec![f64::NAN; xs.len()]),
                    _ => Err("failed"),
                }
            },
        )
        .unwrap_err();
        assert_eq!(f.report.completed_levels, 1);
        assert_eq!(f.report.estimate, Some(0.5));
        assert_eq!(f.report.evaluations, 4);
        match kind {
            0 => assert!(matches!(
                f.error,
                BatchEvaluationError::WrongBatchLength { .. }
            )),
            1 => assert!(matches!(f.error, BatchEvaluationError::NonFinite { .. })),
            _ => assert!(matches!(f.error, BatchEvaluationError::Callback("failed"))),
        }
    }
}
#[test]
fn invalid_limits_do_not_evaluate() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let mut l = limits(EvaluationCache::None);
    l.batch_size = 0;
    let f = evaluate_levels(&map, rule(), l, |_| -> Result<Vec<f64>, ()> {
        panic!("must not evaluate")
    })
    .unwrap_err();
    assert!(matches!(f.error, BatchEvaluationError::InvalidLimits));
}

#[test]
fn independent_analytic_classes() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let fs: [fn(f64) -> f64; 4] = [
        f64::exp,
        f64::sqrt,
        |x| (40.0 * x).cos(),
        |x| 1.0 / (1.0 + ((x - 0.37) / 0.01).powi(2)),
    ];
    let expected = [
        std::f64::consts::E - 1.0,
        2.0 / 3.0,
        40.0f64.sin() / 40.0,
        0.01 * (63.0f64.atan() + 37.0f64.atan()),
    ];
    for (i, f) in fs.into_iter().enumerate() {
        let l = EvaluationLimits {
            max_evaluations: 10000,
            max_levels: 1,
            batch_size: 31,
            cache: EvaluationCache::None,
            error_norm: ErrorNorm::Max,
            tolerance: None,
        };
        let r = evaluate_levels(
            &map,
            RefinementRule::Simpson(SimpsonRule::new(4096).unwrap()),
            l,
            |xs| Ok::<_, ()>(xs.iter().map(|&x| f(x)).collect()),
        )
        .unwrap();
        assert!((r.estimate.unwrap() - expected[i]).abs() < if i == 1 { 1e-6 } else { 1e-10 });
    }
}

#[test]
fn complex_periodic_and_half_step_counts() {
    use num_complex::Complex64 as C;
    use quad_rs::{ContourMap, PeriodicPhase, PeriodicTrapezoidRule};
    struct Circle;
    impl ContourMap for Circle {
        type Input = C;
        type Float = f64;
        fn point(&self, t: f64) -> C {
            C::from_polar(1.0, std::f64::consts::TAU * t)
        }
        fn derivative(&self, t: f64) -> C {
            C::new(0.0, std::f64::consts::TAU) * self.point(t)
        }
    }
    for (phase, count) in [
        (PeriodicPhase::Fixed(0.0), 64),
        (PeriodicPhase::HalfStep, 112),
    ] {
        let mut l = limits(EvaluationCache::Values { max_values: 100 });
        l.max_levels = 3;
        let r = evaluate_levels(
            &Circle,
            RefinementRule::Periodic(PeriodicTrapezoidRule::new(16, phase).unwrap()),
            l,
            |xs| Ok::<_, ()>(xs.iter().map(|&z| C::new(1.0, 0.0) / (z - 0.2)).collect()),
        )
        .unwrap();
        assert_eq!(r.evaluations, count);
        assert!((r.estimate.unwrap() - C::new(0.0, std::f64::consts::TAU)).norm() < 1e-12);
    }
}

#[cfg(feature = "ndarray")]
#[test]
fn array_outputs_preserve_serial_batch_bits() {
    use ndarray::Array1;
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let mut previous = None;
    for size in [1, 7] {
        let mut l = limits(EvaluationCache::Values { max_values: 100 });
        l.batch_size = size;
        let r = evaluate_levels(&map, rule(), l, |xs| {
            Ok::<_, ()>(
                xs.iter()
                    .map(|&x| Array1::from(vec![x * x, x.exp(), x.sin()]))
                    .collect(),
            )
        })
        .unwrap();
        let bits: Vec<_> = r.estimate.unwrap().iter().map(|x| x.to_bits()).collect();
        if let Some(p) = &previous {
            assert_eq!(&bits, p);
        } else {
            previous = Some(bits);
        }
    }
}

#[test]
fn tolerance_is_explicit_smooth_indicator_not_guaranteed_error() {
    use quad_rs::EvaluationTolerance;
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let mut l = limits(EvaluationCache::Values { max_values: 10000 });
    l.max_levels = 12;
    l.max_evaluations = 10000;
    l.tolerance = Some(EvaluationTolerance {
        absolute: 1e-9,
        relative: 0.0,
        consecutive: 2,
    });
    let r = evaluate_levels(&map, rule(), l, |xs| {
        Ok::<_, ()>(xs.iter().map(|x| x.exp()).collect())
    })
    .unwrap();
    assert_eq!(r.stop, EvaluationStop::ToleranceIndicator);
    assert!((r.estimate.unwrap() - (std::f64::consts::E - 1.0)).abs() < 1e-9);
    assert!(r.error_indicator.unwrap() < 1e-9);
    // A feature never sampled can still be missed: the indicator is not a bound.
    let r = evaluate_levels(&map, rule(), l, |xs| {
        Ok::<_, ()>(
            xs.iter()
                .map(|&x| if (x - 0.12345).abs() < 1e-6 { 1.0 } else { 0.0 })
                .collect(),
        )
    })
    .unwrap();
    assert_eq!(r.stop, EvaluationStop::ToleranceIndicator);
    assert_eq!(r.estimate, Some(0.0));
}

#[test]
fn invalid_tolerances_and_refinement_collapse_are_explicit() {
    use quad_rs::EvaluationTolerance;
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let mut l = limits(EvaluationCache::None);
    l.tolerance = Some(EvaluationTolerance {
        absolute: f64::NAN,
        relative: 0.0,
        consecutive: 1,
    });
    assert!(evaluate_levels(&map, rule(), l, |_| Ok::<_, ()>(vec![0.0])).is_err());
    // Fixed-phase shifted periodic samples can disappear on a non-nested level.
    use quad_rs::{PeriodicPhase, PeriodicTrapezoidRule};
    l.tolerance = None;
    let f = evaluate_levels(
        &map,
        RefinementRule::Periodic(PeriodicTrapezoidRule::new(2, PeriodicPhase::HalfStep).unwrap()),
        l,
        |xs| {
            Ok::<_, ()>(
                xs.iter()
                    .map(|&x| if x == 0.25 { 1.0 } else { 0.0 })
                    .collect(),
            )
        },
    )
    .unwrap_err();
    assert!(matches!(
        f.error,
        BatchEvaluationError::UnresolvedRefinement
    ));
    assert_eq!(f.report.completed_levels, 1);
    assert_eq!(f.report.estimate, Some(0.5));
}
