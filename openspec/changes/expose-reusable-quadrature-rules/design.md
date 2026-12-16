# Design

The current ContourPiece trait is private and includes subdivision operations. Propose a minimal public ContourMap with point(t) and derivative(t), with adaptive subdivision retained as a private extension. Fixed-rule callers should not have to implement split/length methods. Existing line/arc types implement the minimal map.

A prepared rule owns coefficients, not tolerances or mutable solve state. Its level exposes parameter, physical point, physical weight and optional embedded weight. Plans own O(N) metadata, not O(N × output dimension) evaluated fields. Provide streaming/iterator access where practical.

Canonical node identifiers are scoped to a prepared rule/map context. Reused coordinates are retained exactly; do not infer identity by approximate floating equality. Gauss–Kronrod h-bisection is explicitly non-nested. Share an allocation-free node/pair iterator with the existing driver rather than allocating a new vector per panel. Preserve centre/pair accumulation grouping.

The earlier order-20 moment discrepancy remains a qualification limit. A new public constructor must not advertise strict accuracy for unqualified generated orders.

## Implemented bounded candidate

Public names are `ContourMap`, `GaussKronrodRule`, `QuadratureNode`, `QuadratureLevel`, `NodeId`, `NodeNesting` and `RuleError`. `GaussKronrodRule::default()` exposes the qualified 10/21 coefficients only. `nodes` streams physical metadata; `level` collects it with one allocation. Both include the mapping derivative exactly once. Maps must be deterministic; no integrand evaluation or convergence decision is performed.

Shared internal centre/pair functions preserve adaptive arithmetic grouping and map/sample order. A generic indexed helper was rejected after scalar regressions; the specialised mapping shares the mathematics without requiring per-panel allocation. Node identity is scoped to the same prepared-rule/map context and is not a global cache key. No public refinement, periodic algorithm, generated-order constructor or custom-map adaptive entrypoint is added.
