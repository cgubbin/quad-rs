# Design

Compute variation for g(t)=f(z(t))z′(t), t∈[0,1], about its mean K. Use the configured output reduction throughout. Define relative error as E/N(K), with zero when both vanish and positive infinity when only the denominator vanishes. Preserve physical samples, quadrature result formulas, the roundoff coefficient and the convergence window. Estimated errors and callback counts may change; public entrypoint signatures do not.

## Validation

Use analytic scalar and contour references, coordinate/amplitude scaling, zero and cancellation cases, vector metrics and physical sample reconstruction. Preserve negative controls for unsampled narrow features. Compare runtime, allocation and callback counts separately; passing tests do not establish arbitrary-integrand completeness.

## Compiler compatibility

The existing dependency uses integer is_multiple_of, stabilised in Rust 1.87. Align the package rust-version and minimum-toolchain CI with that effective requirement rather than claiming unsupported Rust 1.85 compatibility.
