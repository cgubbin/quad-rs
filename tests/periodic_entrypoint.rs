use num_complex::Complex64 as C;
use quad_rs::{
    Circle, Contour, Ellipse, EvaluationStop, FallibleIntegrable, Integrable, IntegratorConfig,
    IntegratorError, PeriodicContour, PeriodicOptions, PeriodicPhase, integrate_complex,
    integrate_complex_fallible,
};
struct Cauchy(f64);
impl Integrable for Cauchy {
    type Float = f64;
    type Input = C;
    type Output = C;
    fn integrand(&self, z: &C) -> C {
        C::new(1.0, 0.0) / (*z - self.0)
    }
}
#[test]
fn default_periodic_and_legacy_paths() {
    let periodic = PeriodicContour::new(
        Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(),
        PeriodicOptions::default(),
    );
    let p = integrate_complex(Cauchy(0.2), periodic, IntegratorConfig::default()).unwrap();
    assert!((p.integral - C::new(0.0, std::f64::consts::TAU)).norm() < 1e-12);
    let evidence = p.periodic.unwrap();
    assert_eq!(evidence.stop, EvaluationStop::ToleranceIndicator);
    assert_eq!(p.evaluations, evidence.last_level_points);
    assert!(!evidence.levels.is_empty());
    let square = Contour::piecewise_linear(vec![
        C::new(-1.0, -1.0),
        C::new(1.0, -1.0),
        C::new(1.0, 1.0),
        C::new(-1.0, 1.0),
        C::new(-1.0, -1.0),
    ]);
    let g = integrate_complex(Cauchy(0.2), square, IntegratorConfig::default()).unwrap();
    assert!(g.periodic.is_none());
    assert!((g.integral - p.integral).norm() < 1e-10);
}
#[test]
fn near_pole_rate_matches_independent_exponential_reference() {
    let options = PeriodicOptions {
        initial_points: 32,
        maximum_points: 256,
        consecutive_checks: 2,
        ..PeriodicOptions::default()
    };
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(0.0)
        .with_relative_tolerance(0.0);
    let p = integrate_complex(
        Cauchy(0.9),
        PeriodicContour::new(Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(), options),
        config,
    )
    .unwrap();
    let e = p.periodic.unwrap();
    assert_eq!(e.stop, EvaluationStop::LevelLimit);
    assert_eq!(e.last_level_points, 256);
    let fit = e.rate.unwrap();
    assert!((fit.decay_per_node + 0.9f64.ln()).abs() < 1e-3);
    // Exact trapezoid Cauchy error: 2π r^N/(1-r^N), independent of the quadrature.
    for l in &e.levels {
        let r = 0.9f64;
        let n = l.points as i32;
        let exact = std::f64::consts::TAU
            * ((r.powi(n / 2) / (1.0 - r.powi(n / 2))) - (r.powi(n) / (1.0 - r.powi(n))));
        assert!((l.difference - exact).abs() < 2e-14);
    }
}
#[test]
fn reversed_rotated_ellipse_half_step_and_explicit_limits() {
    let map = Ellipse::<f64>::new(C::new(0.0, 0.0), 2.0, 0.7, 0.37)
        .unwrap()
        .reversed();
    let options = PeriodicOptions {
        initial_points: 16,
        maximum_points: 256,
        phase: PeriodicPhase::HalfStep,
        ..PeriodicOptions::default()
    };
    let p = integrate_complex(
        Cauchy(0.2),
        PeriodicContour::new(map, options),
        IntegratorConfig::default(),
    )
    .unwrap();
    assert!((p.integral + C::new(0.0, std::f64::consts::TAU)).norm() < 1e-10);
    let e = p.periodic.unwrap();
    assert_eq!(p.evaluations, 2 * e.last_level_points - 16);
}
#[test]
fn errors_and_option_misuse_are_explicit() {
    struct Broken;
    impl FallibleIntegrable for Broken {
        type Float = f64;
        type Input = C;
        type Output = C;
        type Error = &'static str;
        fn fallible_integrand(&self, _: &C) -> Result<C, Self::Error> {
            Err("callback")
        }
    }
    let make = || {
        PeriodicContour::new(
            Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(),
            PeriodicOptions::default(),
        )
    };
    assert!(matches!(
        integrate_complex_fallible(Broken, make(), IntegratorConfig::default()),
        Err(IntegratorError::User("callback"))
    ));
    let config = IntegratorConfig::default().with_max_function_evalutions(15);
    assert!(matches!(
        integrate_complex(Cauchy(0.2), make(), config),
        Err(IntegratorError::ExceededMaxFunctionEvaluations)
    ));
    let bad = PeriodicOptions {
        initial_points: 64,
        maximum_points: 32,
        ..PeriodicOptions::default()
    };
    assert!(matches!(
        integrate_complex(
            Cauchy(0.2),
            PeriodicContour::new(Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(), bad),
            IntegratorConfig::default()
        ),
        Err(IntegratorError::PeriodicRule(_))
    ));
}

#[test]
fn storage_deformation_and_boundary_budgets_are_not_ignored() {
    use std::cell::Cell;
    let map = || Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap();
    let make = || PeriodicContour::new(map(), PeriodicOptions::default());
    assert!(matches!(
        integrate_complex(
            Cauchy(0.2),
            make(),
            IntegratorConfig::default().store_segment_data()
        ),
        Err(IntegratorError::UnsupportedPeriodicOption)
    ));
    let config = IntegratorConfig::default().with_indentation(
        C::new(1.0, 0.0),
        0.1,
        quad_rs::IndentSide::Left,
    );
    assert!(matches!(
        integrate_complex(Cauchy(0.2), make(), config),
        Err(IntegratorError::UnsupportedPeriodicOption)
    ));
    struct Counted<'a>(&'a Cell<usize>);
    impl Integrable for Counted<'_> {
        type Float = f64;
        type Input = C;
        type Output = C;
        fn integrand(&self, z: &C) -> C {
            self.0.set(self.0.get() + 1);
            C::new(1.0, 0.0) / (*z - 0.2)
        }
    }
    for budget in [15, 16, 31, 32, 63] {
        let count = Cell::new(0);
        let result = integrate_complex(
            Counted(&count),
            make(),
            IntegratorConfig::default().with_max_function_evalutions(budget),
        );
        assert!(matches!(
            result,
            Err(IntegratorError::ExceededMaxFunctionEvaluations)
        ));
        assert_eq!(
            count.get(),
            if budget < 16 {
                0
            } else if budget < 32 {
                16
            } else {
                32
            }
        );
    }
}
#[test]
fn rate_decreases_as_the_pole_approaches_the_contour() {
    let mut prior = f64::INFINITY;
    for (r, start, max) in [(0.8, 16, 128), (0.9, 32, 256), (0.97, 128, 1024)] {
        let config = IntegratorConfig::default()
            .with_absolute_tolerance(0.0)
            .with_relative_tolerance(0.0);
        let options = PeriodicOptions {
            initial_points: start,
            maximum_points: max,
            ..PeriodicOptions::default()
        };
        let result = integrate_complex(
            Cauchy(r),
            PeriodicContour::new(Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(), options),
            config,
        )
        .unwrap();
        let rate = result.periodic.unwrap().rate.unwrap().decay_per_node;
        assert!(rate < prior);
        assert!((rate + r.ln()).abs() < 2e-3);
        prior = rate;
    }
}
#[test]
fn single_precision_periodic_entrypoint() {
    use num_complex::Complex32;
    struct Pole32;
    impl Integrable for Pole32 {
        type Float = f32;
        type Input = Complex32;
        type Output = Complex32;
        fn integrand(&self, z: &Complex32) -> Complex32 {
            Complex32::new(1.0, 0.0) / (*z - 0.2)
        }
    }
    let map = Circle::<f32>::new(Complex32::new(0.0, 0.0), 1.0).unwrap();
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(1e-5)
        .with_relative_tolerance(1e-5);
    let result = integrate_complex(
        Pole32,
        PeriodicContour::new(map, PeriodicOptions::default()),
        config,
    )
    .unwrap();
    assert!((result.integral - Complex32::new(0.0, std::f32::consts::TAU)).norm() < 1e-5);
    assert_eq!(
        result.periodic.unwrap().stop,
        EvaluationStop::ToleranceIndicator
    );
}
#[test]
fn cancellation_does_not_create_a_roundoff_rate_fit() {
    struct Primitive;
    impl Integrable for Primitive {
        type Float = f64;
        type Input = C;
        type Output = C;
        fn integrand(&self, z: &C) -> C {
            *z * *z
        }
    }
    let options = PeriodicOptions {
        initial_points: 16,
        maximum_points: 128,
        ..PeriodicOptions::default()
    };
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(0.0)
        .with_relative_tolerance(0.0);
    let result = integrate_complex(
        Primitive,
        PeriodicContour::new(Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap(), options),
        config,
    )
    .unwrap();
    assert!(result.integral.norm() < 1e-13);
    let evidence = result.periodic.unwrap();
    assert!(evidence.rate.is_none());
    assert!(evidence.levels.iter().all(|l| l.magnitude > 1.0));
}
