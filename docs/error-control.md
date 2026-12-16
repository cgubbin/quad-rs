# Error control and feature boundaries

`quad-rs` estimates integration error with embedded Gauss–Kronrod rules. These estimates guide refinement; they are not rigorous bounds for arbitrary functions.

## Absolute and relative tolerance

Let K be the current integral estimate and E the sum of local error estimates. The absolute and relative policies accept their respective diagnostics after the configured number of consecutive checks. The relative diagnostic is E / N(K), where N is the selected output reduction. There is no implicit unit-sized denominator.

For scalar outputs, N is absolute value or complex magnitude. For arrays, `ErrorNorm::Mean` uses the mean component magnitude and `ErrorNorm::Max` uses the largest. The same reduction is used for local errors, variation, roundoff scaling and the global integral scale. These are normwise tolerances, not separate relative guarantees for each component. Scale components appropriately when their physical units differ.

```rust
use quad_rs::{ErrorNorm, IntegratorConfig};
let config = IntegratorConfig::<f64>::default()
    .with_absolute_tolerance(1e-10)
    .with_relative_tolerance(1e-8)
    .with_error_norm(ErrorNorm::Max);
```

For cancellation or a zero integral, supply an absolute tolerance. A zero estimate with positive estimated error cannot satisfy relative-only accuracy. Roundoff, minimum-piece-width and evaluation limits can prevent convergence.

## Parameterised contours

For z(t), with t in [0,1], quadrature acts on g(t) = f(z(t)) z′(t). Local variation is measured about the mean of g on this parameter interval. On a real straight interval this agrees with subtracting the physical interval-average value from f.

Returned samples remain physical: their values are f(z), and their weights include the contour derivative. Sum `sample.value * sample.weight` to reconstruct the retained quadrature estimate. Do not apply another Jacobian.

## Narrow features

Supply known support boundaries, material interfaces and other physical breakpoints through the interval or contour description. More consecutive convergence checks cannot guarantee discovery of an unsampled feature. The default convergence window remains ten checks, and the initial refinement remains mandatory.

When children lose the nonzero response observed by their parent, `IntegratorError::UnresolvedRefinement { point }` identifies catastrophic refinement inconsistency. The point locates the affected piece midpoint; it is not a certified singularity or an exact feature location. Supply appropriate feature boundaries before retrying. The guard does not detect every unsampled feature or partial loss of response.

Run the complete recovery example:

```text
cargo run --example feature_boundaries
```

## Custom outputs

Existing `IntegrationOutput` implementations can use the defaults for `accumulate`, `accumulate_scaled` and `difference_error`. Override them only when storage can be reused while preserving the documented arithmetic, reduction and shape behaviour. `difference_error` must honour its `ErrorNorm` argument; an L2 norm is not interchangeable with Mean or Max.

Custom component reductions can dominate the cost of inexpensive integrands. Benchmark the chosen metric rather than substituting a cheaper, different one.
