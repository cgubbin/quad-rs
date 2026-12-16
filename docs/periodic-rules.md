# Periodic contour rules

`PeriodicTrapezoidRule` supplies fixed trapezoidal levels for a continuous periodic map. Use it for a pulled-back integrand `f(z(t)) z'(t)` on `[0,1)`. The endpoint is not duplicated. Each physical weight is `z'(t)/N`, including orientation and scale.

```rust
use quad_rs::{PeriodicPhase, PeriodicTrapezoidRule};
let coarse = PeriodicTrapezoidRule::<f64>::new(16, PeriodicPhase::Fixed(0.0))?;
let fine = coarse.refined()?;
```

`nodes(&map)` streams the same node metadata as the fixed Gauss–Kronrod rule without allocating or evaluating the integrand. Collect it into caller-owned storage if needed. The map need not implement subdivision. It must be deterministic and the caller must establish periodicity and appropriate regularity; matching endpoint values alone is insufficient. The API does not test smoothness or analyticity.

## Phase and reuse

`Fixed(delta)` uses `(delta + j/N) mod 1`, with `0 <= delta < 1`. Doubling preserves the old parameters exactly: old index `j` becomes new index `2j`. On a level returned by `refined()`, `reused_index(i)` identifies the immediately preceding sample. It is valid only with the unchanged map and integrand context. Function values may be reused, but physical weights halve and must be updated. Node IDs are local to the level and map; ID equality is not a cross-level cache contract.

`HalfStep` uses `(j+1/2)/N`. Doubling changes the physical offset, so it reports `NonNested` and no reusable indices. Evaluating N and 2N levels then requires 3N function calls. Fixed-phase reuse requires 2N calls altogether. No cache is introduced by the rule itself.

Counts must be powers of two and sufficiently small for the floating-point parameter resolution. Invalid counts/phases and unresolved spacing return `RuleError::InvalidPeriodicRule`. Nonfinite mapped coordinates, derivatives or weights return `NonFiniteMapping`. Neither a phase offset nor a finer level regularises a singularity on the integration path.

## Accuracy

For smooth periodic integrands convergence can be rapid. Poles near the contour slow convergence. There is no automatic stopping or rigorous error estimate in this fixed-level API. Differences between levels are empirical indicators only: for example, integrating `z^127` on the unit circle at N=16,32,64,128 aliases to approximately `2πi`, although the true answer is zero. N=256 resolves this example. An independent phase or analytic reference may expose aliasing but is not a general guarantee.

Run `cargo run --example periodic_contour` for a Cauchy integral with explicit caller-owned reuse. It evaluates 16+16 new function values to construct the 32-point result. This is continuous contour quadrature and does not prescribe a simulation grid, output representation or convergence policy.

## Integration through the complex entrypoint

Use `PeriodicContour::new(map, PeriodicOptions)` with `integrate_complex` or `integrate_complex_fallible`. `Circle::<f64>::new(center, radius)` and `Ellipse::<f64>::new(center, a, b, rotation_radians)` supply reusable smooth maps; `reversed()` changes orientation. A caller-defined owned `ContourMap` is also supported. The caller establishes periodicity and regularity.

`PeriodicOptions` selects initial/maximum node counts, phase, a rate-fit window and consecutive indicator checks. Counts are powers of two. Its default two checks are independent of the Gauss–Kronrod tolerance window. Absolute/relative tolerances, evaluation budget and error norm come from `IntegratorConfig`. Reuse is bounded to this integration. Plain `Contour` inputs retain the existing Gauss–Kronrod path; rectangles are never silently treated as smooth periodic contours.

The result's optional `periodic` evidence contains raw successive-level differences, stop reason, final node count and an optional geometric fit. A maximum-node stop returns the achieved estimate with `ExceededMaxIterations`; evaluation-budget exhaustion retains legacy error semantics. For last-complete-estimate budget reports use the bounded `evaluate_levels` API.

Rate fitting uses `log(difference)` against the preceding/coarse node count, following exponential-in-N decay. It needs at least three positive, finite differences above a magnitude-dependent roundoff floor. Nondecaying, invalid or unresolved histories produce `None`. Fitted decay, log residual and extrapolated error are empirical diagnostics, not rigorous error bounds or proof that all features have been sampled. Multiple singularities, cancellation and aliasing can defeat a single-exponential model. A successful numerical termination means the requested indicator checks passed.

Periodic sample retention and contour indentation/deformation are currently rejected with `UnsupportedPeriodicOption`, rather than silently discarded. Nonfinite samples fail explicitly; the periodic route does not perform recursive singularity splitting. Phase offsets do not regularise a pole on the path. Generic maps are owned/static in this entrypoint; the lower-level rule API supports borrowed maps.

Run `cargo run --example periodic_integration` for ordinary integration and an independently checked near-pole rate history. For `1/(z-r)` on a unit circle, the exact trapezoid error is `2π r^N/(1-r^N)` for real `0<r<1`; its leading exponential decay coefficient is `-log(r)`. Tests use this reference at several pole distances.
