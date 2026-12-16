# Fixed-rule nodes and weights

Use `GaussKronrodRule` when the caller evaluates the integrand or owns the convergence criterion. The prepared rule contains coefficients, without tolerances or mutable integration state. The first supported public rule is the default 10/21 Gauss–Kronrod pair.

```rust
use quad_rs::{GaussKronrodRule, LineSegment};
let rule = GaussKronrodRule::<f64>::default();
let map = LineSegment::<f64>::new(0.0, 1.0);
for node in rule.nodes(&map) {
    let node = node?;
    // Evaluate the caller's function at node.point().
    // Multiply by node.weight(); the map derivative is already included.
}
```

`nodes` streams metadata without allocating a level or storing any function values. `level` collects the same metadata for callers arranging their own batches. Nodes are in centre-then-left/right-pair order. `embedded_weight()` is present on the ten embedded Gauss nodes. The caller owns its output storage, accumulation and convergence evidence.

Both paths use the same physical mapping code as the adaptive driver. Existing driver arithmetic and retained-sample ordering are preserved. A fixed rule supplies no automatic error guarantee; an embedded-rule difference is an indicator whose suitability depends on the integrand.

## Continuous maps

Implement `ContourMap` with `point(t)` and its derivative on `t ∈ [0,1]`. A fixed map needs no cloning, length estimate or subdivision implementation. A nonfinite point, derivative or physical weight returns `RuleError::NonFiniteMapping`. Zero derivative is allowed for fixed rules, including stationary points; the adaptive driver's existing degenerate-piece restrictions are unchanged.

Built-in lines, arcs and contour segments implement this public map. Generic maps are supported by the fixed-rule API; this does not add a generic custom-map adaptive entrypoint.

## Identity and nesting

`NodeId` is opaque and scoped to the same prepared-rule and map context. Never compare identities from unrelated maps as global cache keys. Equal physical coordinates do not establish a safe cross-context cache identity.

The default rule reports `NodeNesting::NonNested` under interval bisection. It does not expose a nested refinement API or periodic rule. Reusing a point does not in general mean reusing its old weight. Those contracts belong to the separate periodic/nested-rule extensions.

Run the complete real and custom-circle consumer:

```text
cargo run --example fixed_rule
```
