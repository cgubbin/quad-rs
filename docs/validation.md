# Numerical validation

The regression suite includes analytic real and contour integrals, amplitude and coordinate scaling, consistent Mean/Max reductions, zero and cancellation cases, retained physical samples, callback failures and scratch cleanup. The compact-support example supplies known physical boundaries so that both halves of the profile are resolved.

```sh
cargo test --all-features
cargo test --no-default-features
cargo run --example feature_boundaries
```

A separate [cost probe](../validation/quadrature-cost/README.md) records complete integration timing and allocation counts. It checks analytic answers and reports numerical diagnostics alongside performance. Use separate instrumented and timing builds.

These checks establish the supported fixtures, not a universal error guarantee. A feature missed by all samples can still escape adaptive error estimation. The refinement guard detects a catastrophic loss of parent-level response; it does not certify all narrow or partially sampled features. Use known support and interface boundaries, and test convergence for the physical problem.
