use num_complex::Complex64 as C;
use quad_rs::{CircularArc, ContourMap, GaussKronrodRule, LineSegment, NodeNesting, RuleError};
use std::collections::HashSet;

#[test]
fn default_rule_matches_polynomial_moments_and_embedded_rule() {
    let rule = GaussKronrodRule::<f64>::default();
    let line = LineSegment::new(0f64, 1f64);
    let level = rule.level(&line).unwrap();
    assert_eq!(rule.point_count(), 21);
    assert_eq!(level.nesting(), NodeNesting::NonNested);
    assert_eq!(rule.nesting(), NodeNesting::NonNested);
    assert_eq!(
        level
            .nodes()
            .iter()
            .map(|n| n.id())
            .collect::<HashSet<_>>()
            .len(),
        21
    );
    assert_eq!(
        level
            .nodes()
            .iter()
            .filter(|n| n.embedded_weight().is_some())
            .count(),
        10
    );
    for degree in 0..=19 {
        let expected = 1. / (degree + 1) as f64;
        let kronrod: f64 = level
            .nodes()
            .iter()
            .map(|n| n.weight() * n.point().powi(degree))
            .sum();
        let gauss: f64 = level
            .nodes()
            .iter()
            .filter_map(|n| n.embedded_weight().map(|w| w * n.point().powi(degree)))
            .sum();
        assert!(
            (kronrod - expected).abs() < 2e-13,
            "Kronrod degree {degree}"
        );
        assert!((gauss - expected).abs() < 2e-13, "Gauss degree {degree}");
    }
}
#[test]
fn physical_weights_scale_and_reverse_without_an_extra_jacobian() {
    let rule = GaussKronrodRule::<f64>::default();
    for (a, b) in [(0., 1e-6), (0., 1.), (0., 1e6), (3., -2.)] {
        let line = LineSegment::new(a, b);
        let total: f64 = rule.nodes(&line).map(|n| n.unwrap().weight()).sum();
        assert!((total - (b - a)).abs() < 2e-13 * (b - a).abs());
    }
    let arc = CircularArc::new(C::new(0., 0.), 1., 0., std::f64::consts::PI);
    let total: C = rule
        .nodes(&arc)
        .map(|n| {
            let n = n.unwrap();
            n.weight() / n.point()
        })
        .sum();
    assert!((total - C::new(0., std::f64::consts::PI)).norm() < 2e-13);
    let reversed = CircularArc::new(C::new(0., 0.), 1., std::f64::consts::PI, 0.);
    let reverse: C = rule
        .nodes(&reversed)
        .map(|n| {
            let n = n.unwrap();
            n.weight() / n.point()
        })
        .sum();
    assert!((total + reverse).norm() < 2e-13);
}
#[test]
fn caller_map_needs_no_subdivision_or_clone_implementation() {
    struct Squared;
    impl ContourMap for Squared {
        type Float = f64;
        type Input = f64;
        fn point(&self, t: f64) -> f64 {
            t * t
        }
        fn derivative(&self, t: f64) -> f64 {
            2. * t
        }
    }
    let rule = GaussKronrodRule::<f64>::default();
    let integral: f64 = rule
        .nodes(&Squared)
        .map(|n| {
            let n = n.unwrap();
            n.weight() * n.point()
        })
        .sum();
    assert!((integral - 0.5).abs() < 2e-13);
    let collected = rule.level(&Squared).unwrap();
    let streamed: Vec<_> = rule.nodes(&Squared).map(Result::unwrap).collect();
    for (a, b) in collected.nodes().iter().zip(streamed) {
        assert_eq!(a.id(), b.id());
        assert_eq!(a.parameter().to_bits(), b.parameter().to_bits());
        assert_eq!(a.point().to_bits(), b.point().to_bits());
        assert_eq!(a.weight().to_bits(), b.weight().to_bits());
    }
}
#[test]
fn invalid_mapping_is_reported_without_an_integrand_callback() {
    struct Invalid(bool);
    impl ContourMap for Invalid {
        type Float = f64;
        type Input = f64;
        fn point(&self, t: f64) -> f64 {
            if self.0 { f64::NAN } else { t }
        }
        fn derivative(&self, _: f64) -> f64 {
            if self.0 { 1. } else { f64::INFINITY }
        }
    }
    let rule = GaussKronrodRule::<f64>::default();
    for bad in [Invalid(true), Invalid(false)] {
        assert!(matches!(
            rule.level(&bad),
            Err(RuleError::NonFiniteMapping { node_index: 0 })
        ));
    }
}
#[test]
fn zero_derivative_is_valid_fixed_rule_metadata() {
    struct Constant;
    impl ContourMap for Constant {
        type Float = f64;
        type Input = f64;
        fn point(&self, _: f64) -> f64 {
            3.
        }
        fn derivative(&self, _: f64) -> f64 {
            0.
        }
    }
    assert!(
        GaussKronrodRule::<f64>::default()
            .nodes(&Constant)
            .all(|n| n.unwrap().weight() == 0.)
    );
}
#[test]
fn single_precision_default_rule_has_the_expected_accuracy() {
    let rule = GaussKronrodRule::<f32>::default();
    let line = LineSegment::new(0f32, 1f32);
    for degree in 0..=19 {
        let value: f32 = rule
            .nodes(&line)
            .map(|n| {
                let n = n.unwrap();
                n.weight() * n.point().powi(degree)
            })
            .sum();
        assert!((value - 1. / (degree + 1) as f32).abs() < 2e-6);
    }
}

#[test]
fn streamed_pairs_map_each_node_once_and_report_remaining_length() {
    use std::cell::Cell;
    struct Counted {
        points: Cell<usize>,
        derivatives: Cell<usize>,
    }
    impl ContourMap for Counted {
        type Float = f64;
        type Input = f64;
        fn point(&self, t: f64) -> f64 {
            self.points.set(self.points.get() + 1);
            t
        }
        fn derivative(&self, _: f64) -> f64 {
            self.derivatives.set(self.derivatives.get() + 1);
            1.
        }
    }
    let map = Counted {
        points: Cell::new(0),
        derivatives: Cell::new(0),
    };
    let rule = GaussKronrodRule::<f64>::default();
    let mut nodes = rule.nodes(&map);
    assert_eq!(nodes.len(), 21);
    nodes.next().unwrap().unwrap();
    assert_eq!(nodes.len(), 20);
    for node in nodes {
        node.unwrap();
    }
    assert_eq!(map.points.get(), 21);
    assert_eq!(map.derivatives.get(), 21);
}
