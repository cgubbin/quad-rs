//! Apply a prepared rule without invoking adaptive integration.
use num_complex::Complex64 as C;
use quad_rs::{ContourMap, GaussKronrodRule, LineSegment};

struct Circle;
impl ContourMap for Circle {
    type Float = f64;
    type Input = C;
    fn point(&self, t: f64) -> C {
        C::from_polar(1.0, std::f64::consts::TAU * t)
    }
    fn derivative(&self, t: f64) -> C {
        C::new(0.0, std::f64::consts::TAU) * self.point(t)
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rule = GaussKronrodRule::<f64>::default();
    let interval = LineSegment::<f64>::new(0.0, 1.0);
    let mut real = 0.0;
    for node in rule.nodes(&interval) {
        let node = node?;
        real += node.weight() * node.point().powi(2);
    }
    assert!((real - 1.0 / 3.0).abs() < 2e-13);

    // This is the fixed Gauss–Kronrod rule on a custom continuous map,
    // not an adaptive periodic-trapezoidal integration.
    let level = rule.level(&Circle)?;
    let contour: C = level
        .nodes()
        .iter()
        .map(|node| node.weight() / node.point())
        .sum();
    assert!((contour - C::new(0.0, std::f64::consts::TAU)).norm() < 2e-13);
    println!("real integral: {real}; contour integral: {contour}");
    Ok(())
}
