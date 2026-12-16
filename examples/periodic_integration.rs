//! Smooth periodic integration through the usual complex entrypoint.
use num_complex::Complex64 as C;
use quad_rs::{
    Circle, Integrable, IntegratorConfig, PeriodicContour, PeriodicOptions, integrate_complex,
};
struct Pole(f64);
impl Integrable for Pole {
    type Input = C;
    type Float = f64;
    type Output = C;
    fn integrand(&self, z: &C) -> C {
        C::new(1.0, 0.0) / (*z - self.0)
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let circle = Circle::<f64>::new(C::new(0.0, 0.0), 1.0)?;
    let result = integrate_complex(
        Pole(0.2),
        PeriodicContour::new(circle, PeriodicOptions::default()),
        IntegratorConfig::default(),
    )?;
    assert!((result.integral - C::new(0.0, std::f64::consts::TAU)).norm() < 1e-12);
    println!(
        "integral={}, evaluations={}, error indicator={}",
        result.integral, result.evaluations, result.error
    );
    // Deliberately inspect a bounded near-pole history, rather than stopping early.
    let options = PeriodicOptions {
        initial_points: 32,
        maximum_points: 256,
        ..PeriodicOptions::default()
    };
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(0.0)
        .with_relative_tolerance(0.0);
    let result = integrate_complex(Pole(0.9), PeriodicContour::new(circle, options), config)?;
    let evidence = result.periodic.unwrap();
    let fit = evidence.rate.expect("analytic above-roundoff fixture");
    println!(
        "stop={:?}, nodes={}, fitted decay={}, analytic decay={}",
        evidence.stop,
        evidence.last_level_points,
        fit.decay_per_node,
        -0.9f64.ln()
    );
    assert!((fit.decay_per_node + 0.9f64.ln()).abs() < 1e-3);
    Ok(())
}
