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
