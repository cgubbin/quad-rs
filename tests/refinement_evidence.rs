use quad_rs::{Integrable, IntegratorConfig, IntegratorError, integrate_real};
struct Profile {
    amplitude: f64,
    length: f64,
}
impl Integrable for Profile {
    type Float = f64;
    type Input = f64;
    type Output = f64;
    fn integrand(&self, x: &f64) -> f64 {
        let u = (x / self.length - 0.5) / 0.001;
        if u.abs() < 1. {
            self.amplitude / self.length * (1. - u * u) / 0.001
        } else {
            0.
        }
    }
}
fn config(window: usize) -> IntegratorConfig<f64> {
    IntegratorConfig::default()
        .with_absolute_tolerance(1e-8)
        .with_relative_tolerance(0.)
        .with_tolerance_window(window)
}
#[test]
fn observed_peak_disappearance_is_an_explicit_failure() {
    for window in [1, 2, 10] {
        let result = integrate_real(
            Profile {
                amplitude: 1.,
                length: 1.,
            },
            vec![0., 1.],
            config(window),
        );
        assert!(matches!(result,Err(IntegratorError::UnresolvedRefinement{point})if point==0.5));
    }
}
#[test]
fn rejection_scales_with_amplitude_and_coordinates() {
    for amplitude in [1e-12, 1., 1e12] {
        for length in [1e-6, 1., 1e6] {
            let result = integrate_real(Profile { amplitude, length }, vec![0., length], config(1));
            assert!(matches!(
                result,
                Err(IntegratorError::UnresolvedRefinement { .. })
            ));
        }
    }
}
#[test]
fn physical_support_breakpoints_resolve_both_halves() {
    for window in [1, 2, 10] {
        let result = integrate_real(
            Profile {
                amplitude: 1.,
                length: 1.,
            },
            vec![0., 0.499, 0.5, 0.501, 1.],
            config(window),
        )
        .unwrap();
        assert!((result.integral - 4. / 3.).abs() < 1e-8);
        assert!(result.error < 1e-8);
    }
}
#[test]
fn resolved_cancellation_does_not_look_like_child_response_collapse() {
    struct Odd;
    impl Integrable for Odd {
        type Float = f64;
        type Input = f64;
        type Output = f64;
        fn integrand(&self, x: &f64) -> f64 {
            x - 0.5
        }
    }
    let result = integrate_real(Odd, vec![0., 1.], config(1)).unwrap();
    assert!(result.integral.abs() < 1e-12);
    assert!(result.error < 1e-8);
}

#[test]
fn fallible_and_complex_entrypaths_preserve_the_diagnostic() {
    use num_complex::Complex64 as C;
    use quad_rs::{
        Contour, FallibleIntegrable, integrate_complex, integrate_complex_fallible,
        integrate_real_fallible,
    };

    let result = integrate_real_fallible(
        Profile {
            amplitude: 1.,
            length: 1.,
        },
        vec![0., 1.],
        config(1),
    );
    assert!(matches!(
        result,
        Err(IntegratorError::UnresolvedRefinement { .. })
    ));
    struct ComplexProfile;
    impl Integrable for ComplexProfile {
        type Float = f64;
        type Input = C;
        type Output = C;
        fn integrand(&self, z: &C) -> C {
            let v = Profile {
                amplitude: 1.,
                length: 1.,
            }
            .integrand(&z.re);
            C::new(v, 0.3 * v)
        }
    }
    impl FallibleIntegrable for ComplexProfile {
        type Float = f64;
        type Input = C;
        type Output = C;
        type Error = ();
        fn fallible_integrand(&self, z: &C) -> Result<C, ()> {
            Ok(self.integrand(z))
        }
    }
    let contour = || Contour::piecewise_linear(vec![C::new(0., 0.2), C::new(1., 0.2)]);
    assert!(matches!(
        integrate_complex(ComplexProfile, contour(), config(1)),
        Err(IntegratorError::UnresolvedRefinement { .. })
    ));
    assert!(matches!(
        integrate_complex_fallible(ComplexProfile, contour(), config(1)),
        Err(IntegratorError::UnresolvedRefinement { .. })
    ));
}
#[cfg(feature = "ndarray")]
#[test]
fn array_mean_and_max_reject_lost_response() {
    use ndarray::Array1;
    use quad_rs::ErrorNorm;
    struct Vector;
    impl Integrable for Vector {
        type Float = f64;
        type Input = f64;
        type Output = Array1<f64>;
        fn integrand(&self, x: &f64) -> Self::Output {
            let v = Profile {
                amplitude: 1.,
                length: 1.,
            }
            .integrand(x);
            Array1::from_vec(vec![v, -0.5 * v])
        }
    }
    for mode in [ErrorNorm::Mean, ErrorNorm::Max] {
        assert!(matches!(
            integrate_real(Vector, vec![0., 1.], config(1).with_error_norm(mode)),
            Err(IntegratorError::UnresolvedRefinement { .. })
        ));
    }
}

impl quad_rs::FallibleIntegrable for Profile {
    type Float = f64;
    type Input = f64;
    type Output = f64;
    type Error = ();
    fn fallible_integrand(&self, x: &f64) -> Result<f64, ()> {
        Ok(self.integrand(x))
    }
}
