# Correct error estimation and tolerance scaling

## Why

Local variation must be computed for the pulled-back integrand on each contour piece. Relative tolerance must scale with the integral magnitude, including below unit magnitude. Vector Mean/Max reductions must remain consistent across raw error, variation, roundoff and global scaling.

## What changes

Compute variation for g(t)=f(z(t))z′(t), t∈[0,1], about its mean K. Use the configured output reduction throughout. Define relative error as E/N(K), with zero when both vanish and positive infinity when only the denominator vanishes. Preserve physical samples, quadrature result formulas, the roundoff coefficient and the convergence window. Estimated errors and callback counts may change; public entrypoint signatures do not.

## Impact

Implementation and targeted numerical regressions in quad-rs. Versions and dependency constraints remain unchanged in this PR; publication is a separate coordinated gate.

The compiler minimum is declared and tested as Rust 1.87, matching the existing trellis-runner 0.6 dependency. Rust 1.85 cannot compile that dependency's integer is_multiple_of calls. No dependency version is changed.
