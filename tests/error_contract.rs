use num_complex::Complex64 as C;
use quad_rs::{
    CircularArc, Contour, ContourSegment, FallibleIntegrable, Integrable, IntegratorConfig,
    integrate_complex, integrate_complex_fallible, integrate_real, integrate_real_fallible,
};
struct Real<F>(F);
impl<F: Fn(&f64) -> f64> Integrable for Real<F> {
    type Float = f64;
    type Input = f64;
    type Output = f64;
    fn integrand(&self, x: &f64) -> f64 {
        (self.0)(x)
    }
}
struct Complex<F>(F);
impl<F: Fn(&C) -> C> Integrable for Complex<F> {
    type Float = f64;
    type Input = C;
    type Output = C;
    fn integrand(&self, z: &C) -> C {
        (self.0)(z)
    }
}
struct Fallible<T>(T);
impl<T: Integrable> FallibleIntegrable for Fallible<T> {
    type Float = T::Float;
    type Input = T::Input;
    type Output = T::Output;
    type Error = ();
    fn fallible_integrand(&self, x: &Self::Input) -> Result<Self::Output, ()> {
        Ok(self.0.integrand(x))
    }
}
fn absolute() -> IntegratorConfig<f64> {
    IntegratorConfig::default()
        .with_absolute_tolerance(1e-8)
        .with_relative_tolerance(0.)
        .with_tolerance_window(1)
}
fn relative() -> IntegratorConfig<f64> {
    IntegratorConfig::default()
        .with_absolute_tolerance(0.)
        .with_relative_tolerance(1e-8)
        .with_tolerance_window(1)
}
#[test]
fn relative_only_preserves_accuracy_under_amplitude_scaling() {
    let mut callbacks = None;
    for amplitude in [1., 1e-6, 1e-12] {
        let expected = amplitude * (1. - 300f64.cos()) / 300.;
        let make = || Real(move |x: &f64| amplitude * (300. * x).sin());
        let a = integrate_real(make(), vec![0., 1.], relative()).unwrap();
        let b = integrate_real_fallible(Fallible(make()), vec![0., 1.], relative()).unwrap();
        assert!(((a.integral - expected) / expected).abs() < 1e-8);
        assert_eq!(a.integral.to_bits(), b.integral.to_bits());
        assert!(a.error / a.integral.abs() < 1e-8);
        if let Some(n) = callbacks {
            assert_eq!(a.evaluations, n)
        } else {
            callbacks = Some(a.evaluations)
        }
    }
}
#[test]
fn variation_is_consistent_under_straight_interval_rescaling() {
    let expected = (0.371f64.powi(2) + 0.629f64.powi(2)) / 2.;
    let mut callbacks = None;
    for length in [1e-6, 1., 1e6] {
        let r = integrate_real(
            Real(move |x: &f64| (x / length - 0.371).abs() / length),
            vec![0., length],
            absolute(),
        )
        .unwrap();
        assert!((r.integral - expected).abs() < 1e-8);
        assert!(r.error < 1e-8);
        if let Some(n) = callbacks {
            assert_eq!(r.evaluations, n)
        } else {
            callbacks = Some(r.evaluations)
        }
    }
}
#[test]
fn zero_integrand_can_satisfy_relative_only_accuracy() {
    let r = integrate_real(Real(|_: &f64| 0.), vec![0., 1.], relative()).unwrap();
    assert_eq!(r.integral, 0.);
    assert_eq!(r.error, 0.);
    assert!(r.evaluations > 21);
}
#[test]
fn unattainable_relative_only_cancellation_is_not_reported_as_success() {
    let r = integrate_real(
        Real(|x: &f64| x - 0.5),
        vec![0., 1.],
        relative().with_max_function_evalutions(500),
    );
    assert!(r.is_err());
}
#[test]
fn complex_straight_response_and_samples_retain_physical_conventions() {
    let end = C::new(2e-6, 3e-6);
    let value = C::new(0.7, -0.4);
    let make = || Complex(move |_: &C| value);
    let a = integrate_complex(
        make(),
        Contour::piecewise_linear(vec![C::new(0., 0.), end]),
        absolute().store_segment_data(),
    )
    .unwrap();
    let b = integrate_complex_fallible(
        Fallible(make()),
        Contour::piecewise_linear(vec![C::new(0., 0.), end]),
        absolute(),
    )
    .unwrap();
    assert!((a.integral - value * end).norm() < 1e-18);
    assert_eq!(a.integral, b.integral);
    let samples = a.samples.unwrap();
    let mut reconstruction = C::new(0., 0.);
    for s in samples.samples {
        assert_eq!(s.value, value);
        reconstruction += s.value * s.weight;
    }
    assert!((reconstruction - a.integral).norm() < 1e-18);
}
#[test]
fn curved_and_reversed_contours_have_analytic_integrals() {
    for radius in [1e-3, 1., 1e3] {
        for reverse in [false, true] {
            let c = Contour::from_pieces(vec![ContourSegment::CircularArc(CircularArc::new(
                C::new(0., 0.),
                radius,
                0.,
                std::f64::consts::PI,
            ))]);
            let c = if reverse { c.reverse() } else { c };
            let r = integrate_complex(Complex(|z: &C| C::new(1., 0.) / z), c, relative()).unwrap();
            let expected = C::new(
                0.,
                if reverse {
                    -std::f64::consts::PI
                } else {
                    std::f64::consts::PI
                },
            );
            assert!((r.integral - expected).norm() < 1e-10);
            assert!(r.error / r.integral.norm() < 1e-8);
        }
    }
}
#[cfg(feature = "ndarray")]
#[test]
fn duplicating_constant_components_does_not_change_mean_or_max_accuracy() {
    use ndarray::Array1;
    use quad_rs::ErrorNorm;
    struct Ones(usize);
    impl Integrable for Ones {
        type Float = f64;
        type Input = f64;
        type Output = Array1<f64>;
        fn integrand(&self, _: &f64) -> Self::Output {
            Array1::ones(self.0)
        }
    }
    for mode in [ErrorNorm::Mean, ErrorNorm::Max] {
        let mut error = None;
        for n in [1, 16, 256, 4096] {
            let r = integrate_real(
                Ones(n),
                vec![0., 1.],
                absolute()
                    .with_absolute_tolerance(1e-13)
                    .with_error_norm(mode)
                    .with_max_function_evalutions(1000),
            )
            .unwrap();
            assert!(r.integral.iter().all(|x| (x - 1.).abs() < 1e-13));
            assert!(r.error < 1e-13);
            assert_eq!(r.evaluations, 63);
            if let Some(e) = error {
                assert_eq!(r.error.to_bits(), e)
            } else {
                error = Some(r.error.to_bits())
            }
        }
    }
}
#[test]
fn curved_response_matches_explicit_parameter_integral() {
    struct Parameter<F>(F);
    impl<F: Fn(&f64) -> C> Integrable for Parameter<F> {
        type Float = f64;
        type Input = f64;
        type Output = C;
        fn integrand(&self, t: &f64) -> C {
            (self.0)(t)
        }
    }
    let arc = CircularArc::new(C::new(0.4, -0.1), 1.2, 0.2, 1.7);
    let point = |t: f64| C::new(0.4, -0.1) + C::from_polar(1.2, 0.2 + 1.5 * t);
    let derivative = |t: f64| C::new(0., 1.5) * C::from_polar(1.2, 0.2 + 1.5 * t);
    let expected = point(1.).exp() - point(0.).exp();
    let explicit = integrate_real(
        Parameter(|t: &f64| derivative(*t) * point(*t).exp()),
        vec![0., 1.],
        absolute().with_absolute_tolerance(1e-10),
    )
    .unwrap();
    let physical = integrate_complex(
        Complex(|z: &C| z.exp()),
        Contour::from_pieces(vec![ContourSegment::CircularArc(arc)]),
        absolute().with_absolute_tolerance(1e-10),
    )
    .unwrap();
    assert!((physical.integral - expected).norm() < 1e-10);
    assert!((explicit.integral - expected).norm() < 1e-10);
    assert!((physical.integral - explicit.integral).norm() < 1e-12);
    assert!((physical.error - explicit.error).abs() < 1e-12);
}

#[test]
fn single_precision_relative_tolerance_handles_small_amplitudes() {
    struct R;
    impl Integrable for R {
        type Float = f32;
        type Input = f32;
        type Output = f32;
        fn integrand(&self, x: &f32) -> f32 {
            1e-12 * (30. * x).sin()
        }
    }
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(0.)
        .with_relative_tolerance(1e-3)
        .with_tolerance_window(1);
    let r = integrate_real(R, vec![0., 1.], config).unwrap();
    let expected = (1e-12_f32 as f64) * (1. - 30f64.cos()) / 30.;
    assert!(((r.integral as f64 - expected) / expected).abs() < 1e-3);
    assert!(r.error / r.integral.abs() < 1e-3);
}
