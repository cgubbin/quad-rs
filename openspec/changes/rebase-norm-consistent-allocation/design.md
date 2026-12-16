# Design

Add provided accumulate, accumulate_scaled and difference_error methods. Defaults reproduce the existing owned operations. Optimise equal-shape complex-f64 arrays on real-f64 domains with owned broadcasting fallback. Reuse two integration-local scratch buffers with unwind cleanup. Preserve reduction order and the independent corrected reference. No global cache or stopping-policy change.

## Validation

Use analytic scalar and contour references, coordinate/amplitude scaling, zero and cancellation cases, vector metrics and physical sample reconstruction. Preserve negative controls for unsampled narrow features. Compare runtime, allocation and callback counts separately; passing tests do not establish arbitrary-integrand completeness.
