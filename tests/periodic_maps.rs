use num_complex::Complex64 as C;
use quad_rs::{Circle, ContourMap, Ellipse, PeriodicPhase, PeriodicTrapezoidRule};
use std::f64::consts::TAU;
#[test]
fn ellipse_metadata_matches_independent_loop() {
    let center = C::new(0.2, -0.3);
    let (a, b) = (2.0, 0.7);
    let map = Ellipse::<f64>::new(center, a, b, 0.0).unwrap();
    let rule = PeriodicTrapezoidRule::new(32, PeriodicPhase::Fixed(0.0)).unwrap();
    for (j, p) in rule.nodes(&map).enumerate() {
        let p = p.unwrap();
        let t = j as f64 / 32.0;
        let (s, c) = (TAU * t).sin_cos();
        let point = center + C::new(a * c, b * s);
        let weight = C::new(TAU * (-a * s), TAU * (b * c)) / 32.0;
        assert_eq!(p.point().re.to_bits(), point.re.to_bits());
        assert_eq!(p.point().im.to_bits(), point.im.to_bits());
        assert_eq!(p.weight().re.to_bits(), weight.re.to_bits());
        assert_eq!(p.weight().im.to_bits(), weight.im.to_bits());
    }
}
#[test]
fn rotated_ellipse_reverses_and_derivative_is_independent() {
    let map = Ellipse::<f64>::new(C::new(0.2, -0.3), 2.0, 0.7, 0.41).unwrap();
    let reversed = map.reversed();
    for t in [0.125, 0.4, 0.7] {
        assert!((reversed.point(t) - map.point(1.0 - t)).norm() < 2e-15);
        assert!((reversed.derivative(t) + map.derivative(1.0 - t)).norm() < 2e-14);
        let h = 1e-6;
        let numerical = (map.point(t + h) - map.point(t - h)) / (2.0 * h);
        assert!((numerical - map.derivative(t)).norm() < 2e-9);
    }
}
#[test]
fn circle_cauchy_and_invalid_geometry() {
    let map = Circle::<f64>::new(C::new(0.0, 0.0), 1.0).unwrap();
    let rule = PeriodicTrapezoidRule::new(32, PeriodicPhase::Fixed(0.0)).unwrap();
    let value: C = rule
        .nodes(&map)
        .map(|p| {
            let p = p.unwrap();
            p.weight() / (p.point() - 0.2)
        })
        .sum();
    assert!((value - C::new(0.0, TAU)).norm() < 1e-12);
    assert!(Circle::<f64>::new(C::new(f64::NAN, 0.0), 1.0).is_err());
    assert!(Circle::<f64>::new(C::new(0.0, 0.0), 0.0).is_err());
    assert!(Ellipse::<f64>::new(C::new(0.0, 0.0), 1.0, -1.0, 0.0).is_err());
}
#[test]
fn half_step_circle_nodes_form_conjugate_pairs() {
    let map = Circle::<f64>::new(C::new(0.2, 0.0), 1.0).unwrap();
    let rule = PeriodicTrapezoidRule::new(32, PeriodicPhase::HalfStep).unwrap();
    let points: Vec<_> = rule.nodes(&map).map(|p| p.unwrap().point()).collect();
    for j in 0..32 {
        assert!((points[j] - points[31 - j].conj()).norm() < 2e-15);
    }
}
