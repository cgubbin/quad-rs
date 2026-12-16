use num_complex::Complex64 as C;
use quad_rs::{ContourMap, NodeNesting, PeriodicPhase, PeriodicTrapezoidRule, RuleError};
use std::f64::consts::TAU;
struct Ellipse {
    a: f64,
    b: f64,
    direction: f64,
}
impl ContourMap for Ellipse {
    type Float = f64;
    type Input = C;
    fn point(&self, t: f64) -> C {
        let s = self.direction * TAU * t;
        C::new(self.a * s.cos(), self.b * s.sin())
    }
    fn derivative(&self, t: f64) -> C {
        let s = self.direction * TAU * t;
        self.direction * TAU * C::new(-self.a * s.sin(), self.b * s.cos())
    }
}
fn circle() -> Ellipse {
    Ellipse {
        a: 1.0,
        b: 1.0,
        direction: 1.0,
    }
}
fn integrate(map: &Ellipse, n: usize, f: impl Fn(C) -> C) -> C {
    PeriodicTrapezoidRule::new(n, PeriodicPhase::Fixed(0.0))
        .unwrap()
        .nodes(map)
        .map(|p| {
            let p = p.unwrap();
            p.weight() * f(p.point())
        })
        .sum()
}
#[test]
fn cauchy_convergence_and_near_contour_slowdown() {
    let exact = C::new(0.0, TAU);
    let error = |r, n| (integrate(&circle(), n, |z| C::new(1.0, 0.0) / (z - r)) - exact).norm();
    assert!(error(0.2, 32) < 1e-12);
    assert!(error(0.9, 32) > 1e-2);
    assert!(error(0.9, 64) < error(0.9, 32));
    assert!(error(0.9, 256) < 1e-10);
}
#[test]
fn ellipse_primitive_cauchy_and_orientation() {
    for direction in [-1.0, 1.0] {
        let map = Ellipse {
            a: 2.0,
            b: 0.7,
            direction,
        };
        assert!(integrate(&map, 128, |z| z * z).norm() < 1e-12);
        let expected = C::new(0.0, direction * TAU);
        assert!((integrate(&map, 128, |z| C::new(1.0, 0.0) / z) - expected).norm() < 1e-12);
    }
}
#[test]
fn fixed_phase_exact_nesting_and_updated_weights() {
    let map = circle();
    for phase in [0.0, 0.123, 0.999] {
        let a = PeriodicTrapezoidRule::new(16, PeriodicPhase::Fixed(phase)).unwrap();
        let b = a.refined().unwrap();
        assert_eq!(b.nesting(), NodeNesting::Nested);
        let old: Vec<_> = a.nodes(&map).map(Result::unwrap).collect();
        let new: Vec<_> = b.nodes(&map).map(Result::unwrap).collect();
        let mut evaluations = old.len();
        for (i, node) in new.iter().enumerate() {
            if let Some(j) = b.reused_index(i) {
                assert_eq!(node.parameter().to_bits(), old[j].parameter().to_bits());
                assert_eq!(node.point(), old[j].point());
                assert_eq!(node.weight(), old[j].weight() * 0.5);
            } else {
                evaluations += 1;
            }
        }
        assert_eq!(evaluations, 32);
        assert_eq!(a.reused_index(0), None);
        assert_eq!(b.reused_index(32), None);
    }
}
#[test]
fn half_step_explicitly_non_nested() {
    let map = circle();
    let a = PeriodicTrapezoidRule::new(16, PeriodicPhase::HalfStep).unwrap();
    let b = a.refined().unwrap();
    assert_eq!(b.nesting(), NodeNesting::NonNested);
    let old: Vec<_> = a.nodes(&map).map(|p| p.unwrap().parameter()).collect();
    for (i, p) in b.nodes(&map).enumerate() {
        assert_eq!(b.reused_index(i), None);
        let t = p.unwrap().parameter();
        assert!(t > 0.0 && t < 1.0);
        assert!(!old.contains(&t));
    }
    assert_eq!(old.len() + b.point_count(), 48);
}
#[test]
fn aliasing_is_not_convergence_evidence() {
    // Integral of z^127 is zero, but several dyadic levels alias it to 2πi.
    let values: Vec<_> = [16, 32, 64, 128]
        .into_iter()
        .map(|n| integrate(&circle(), n, |z| z.powu(127)))
        .collect();
    for v in &values {
        assert!(v.norm() > 6.0);
    }
    for p in values.windows(2) {
        assert!((p[1] - p[0]).norm() < 1e-12);
    }
    assert!(integrate(&circle(), 256, |z| z.powu(127)).norm() < 1e-12);
}
#[test]
fn rejects_invalid_parameters_and_nonfinite_maps() {
    for n in [0, 3, usize::MAX] {
        assert!(matches!(
            PeriodicTrapezoidRule::new(n, PeriodicPhase::Fixed(0.0)),
            Err(RuleError::InvalidPeriodicRule)
        ));
    }
    for p in [-0.1, 1.0, f64::INFINITY, f64::NAN] {
        assert!(PeriodicTrapezoidRule::new(16, PeriodicPhase::Fixed(p)).is_err());
    }
    assert!(PeriodicTrapezoidRule::<f32>::new(1 << 22, PeriodicPhase::HalfStep).is_err());
    let bad = Ellipse {
        a: f64::INFINITY,
        b: 1.0,
        direction: 1.0,
    };
    let rule = PeriodicTrapezoidRule::new(16, PeriodicPhase::HalfStep).unwrap();
    assert!(matches!(
        rule.nodes(&bad).next().unwrap(),
        Err(RuleError::NonFiniteMapping { .. })
    ));
}
#[test]
fn f32_and_iterator_contract() {
    struct Identity;
    impl ContourMap for Identity {
        type Float = f32;
        type Input = f32;
        fn point(&self, t: f32) -> f32 {
            t
        }
        fn derivative(&self, _: f32) -> f32 {
            1.0
        }
    }
    let rule = PeriodicTrapezoidRule::new(32, PeriodicPhase::HalfStep).unwrap();
    let mut it = rule.nodes(&Identity);
    assert_eq!(it.len(), 32);
    let first = it.next().unwrap().unwrap();
    assert_eq!(it.len(), 31);
    assert!(first.embedded_weight().is_none());
    let sum = first.weight() + it.map(|p| p.unwrap().weight()).sum::<f32>();
    assert_eq!(sum, 1.0);
}
