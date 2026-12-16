use quad_rs::{LineSegment, SimpsonRule};
#[test]
fn polynomial_exactness_and_embedded_rule() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let rule = SimpsonRule::new(8).unwrap();
    for degree in 0..=3 {
        let mut fine = 0.0;
        let mut coarse = 0.0;
        for p in rule.nodes(&map) {
            let p = p.unwrap();
            let value = p.point().powi(degree);
            fine += p.weight() * value;
            coarse += p.embedded_weight().unwrap_or(0.0) * value;
        }
        let exact = 1.0 / f64::from(degree + 1);
        assert!((fine - exact).abs() < 1e-14);
        assert!((coarse - exact).abs() < 1e-14);
    }
}
#[test]
fn exact_nesting_with_changed_weights() {
    let map = LineSegment::<f64>::new(-2.0, 3.0);
    let a = SimpsonRule::new(8).unwrap();
    let b = a.refined().unwrap();
    let old: Vec<_> = a.nodes(&map).map(Result::unwrap).collect();
    let mut calls = old.len();
    for (i, node) in b.nodes(&map).enumerate() {
        let node = node.unwrap();
        if let Some(j) = b.reused_index(i) {
            assert_eq!(node.point().to_bits(), old[j].point().to_bits());
            assert_eq!(node.embedded_weight(), Some(old[j].weight()));
        } else {
            calls += 1;
        }
    }
    assert_eq!(calls, 17);
    assert_eq!(a.reused_index(0), None);
}
#[test]
fn simpson_difference_has_correct_smooth_error_relation() {
    let map = LineSegment::<f64>::new(0.0, 1.0);
    let rule = SimpsonRule::new(4).unwrap();
    let mut fine = 0.0;
    let mut coarse = 0.0;
    for p in rule.nodes(&map) {
        let p = p.unwrap();
        let v = p.point().powi(4);
        fine += p.weight() * v;
        coarse += p.embedded_weight().unwrap_or(0.0) * v;
    }
    assert!(((fine - 0.2).abs() - (fine - coarse).abs() / 15.0).abs() < 1e-14);
}
#[test]
fn rejects_invalid_counts() {
    for n in [0, 1, 3, usize::MAX] {
        assert!(SimpsonRule::<f64>::new(n).is_err());
    }
    let rule = SimpsonRule::<f32>::new(1 << 21).unwrap();
    assert!(rule.refined().is_err());
}
