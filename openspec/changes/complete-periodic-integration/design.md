# Design

Preserve the existing two generic parameters and result type of complex entrypoints. An explicit contour wrapper selects periodic execution; existing Contour callers retain default Gauss–Kronrod execution. Generic continuous periodic maps remain caller-owned representations with a regularity contract. Circle/ellipse types supply common smooth maps directly.

Reuse the bounded rule/evaluation machinery, including directed physical weights and failures. Do not silently ignore sample storage, deformation or singularity policies: implement supported combinations or reject them explicitly. Maximum node counts and request budgets are distinct limits. Returned error evidence must distinguish empirical differences/rate fits from bounds.

Fit exponential decay against node count, not merely refinement index: analytic periodic trapezoid errors scale like exp(-a N). Retain raw differences, decline fits at the roundoff floor or without enough reliable levels, and keep aliasing/unsampled-feature negative controls. Rate extrapolation does not certify convergence, locate every singularity or regularise a pole on the contour.

Audit issue17's local-adaptivity/performance requests separately: global dyadic refinement has no universal sample-count advantage over local Simpson. Unsupported claims cannot be satisfied by changing acceptance wording. Additional algorithms require measured justification and original issue coverage must remain explicit.

## Implemented API and support boundary

Existing complex entrypoints accept `impl Into<ComplexIntegrationContour<F>>`, retaining their two named type parameters. Plain `Contour<F>` selects the original backend. `PeriodicContour::new(map, PeriodicOptions)` opts into the shared bounded periodic engine. Maps are owned/static in this entrypoint; lower-level fixed rules retain borrowed-map support. No mandatory parallel runtime or simulation discretisation is introduced.

`IntegrationResult.periodic` contains raw level history, optional fitted evidence, stop and final count; direct struct literals need the new field. `EvaluationReport` gains complete-level history. New typed IntegratorError variants require downstream exhaustive-match updates. Periodic options control their own consecutive-check window (default2), rather than silently applying the legacy GK window10. Existing absolute/relative tolerances and evaluation budgets remain honoured. Sample storage and indentation/deformation are explicitly rejected on the new route; nonfinite values fail instead of recursive periodic contour splitting.

Validation includes exact hand-loop ellipse metadata, all existing default numerical/sample/allocation fingerprints against0.6, f32, callback/budget/unsupported-option controls and analytic Cauchy differences/rates at multiple pole distances. Exponential fits decline invalid and roundoff-dominated data. A tolerance indicator remains empirical and does not exclude unsampled aliasing.
