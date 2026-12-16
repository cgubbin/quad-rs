//! Caller-owned evaluation and exact reuse on a smooth periodic contour.
use num_complex::Complex64 as C;
use quad_rs::{ContourMap, PeriodicPhase, PeriodicTrapezoidRule};
use std::f64::consts::TAU;
struct Circle;
impl ContourMap for Circle {
    type Float = f64;
    type Input = C;
    fn point(&self, t: f64) -> C {
        C::from_polar(1.0, TAU * t)
    }
    fn derivative(&self, t: f64) -> C {
        C::new(0.0, TAU) * self.point(t)
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let map = Circle;
    let coarse = PeriodicTrapezoidRule::new(16, PeriodicPhase::Fixed(0.0))?;
    let values: Vec<C> = coarse
        .nodes(&map)
        .map(|node| node.map(|p| C::new(1.0, 0.0) / (p.point() - 0.2)))
        .collect::<Result<_, _>>()?;
    let fine = coarse.refined()?;
    let mut calls = values.len();
    let mut integral = C::new(0.0, 0.0);
    for (i, node) in fine.nodes(&map).enumerate() {
        let node = node?;
        let value = if let Some(old) = fine.reused_index(i) {
            values[old]
        } else {
            calls += 1;
            C::new(1.0, 0.0) / (node.point() - 0.2)
        };
        // Reuse values, not old weights: all weights change under refinement.
        integral += node.weight() * value;
    }
    assert_eq!(calls, 32);
    assert!((integral - C::new(0.0, TAU)).norm() < 1e-12);
    println!("integral={integral}; evaluations={calls}");
    // This known analytic reference qualifies the example, not arbitrary inputs.
    // Successive-level agreement alone does not establish accuracy.
    Ok(())
}
