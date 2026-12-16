use quad_rs::{Integrable, IntegratorConfig, IntegratorError, integrate_real};

struct Peak;
impl Integrable for Peak {
    type Float = f64;
    type Input = f64;
    type Output = f64;
    fn integrand(&self, x: &f64) -> f64 {
        let u = (x - 0.5) / 0.001;
        if u.abs() < 1.0 {
            (1.0 - u * u) / 0.001
        } else {
            0.0
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = IntegratorConfig::default()
        .with_absolute_tolerance(1e-8)
        .with_relative_tolerance(0.0);
    match integrate_real(Peak, vec![0.0, 1.0], config.clone()) {
        Err(IntegratorError::UnresolvedRefinement { point }) => {
            println!("Unresolved refinement near {point}; adding known support boundaries.");
        }
        Err(error) => return Err(error.into()),
        Ok(_) => return Err("expected a diagnostic for the unresolved peak".into()),
    }
    let result = integrate_real(Peak, vec![0.0, 0.499, 0.5, 0.501, 1.0], config)?;
    assert!((result.integral - 4.0 / 3.0).abs() < 1e-8);
    println!(
        "integral: {}, estimated error: {}",
        result.integral, result.error
    );
    Ok(())
}
