# Changelog

## 0.7.0

- Complete periodic integration through `integrate_complex` and its fallible counterpart using an explicit `PeriodicContour`.
- Add reusable Circle/Ellipse maps, initial/maximum counts and independent periodic indicator-window controls.
- Return successive-level history and optional empirical exponential-rate evidence, with explicit roundoff/invalid-history rejection.
- Preserve existing piecewise-contour Gauss–Kronrod execution. Reject unsupported periodic sample-storage/deformation combinations explicitly.
- `IntegrationResult` gains optional periodic diagnostics; `EvaluationReport` gains level history; `IntegratorError` gains periodic variants. Downstream exhaustive matches and direct struct literals need updating.

## 0.6.0

- Expose prepared default 10/21 Gauss–Kronrod nodes and physical weights, with a minimal continuous map interface.
- Add periodic fixed levels with distinct fixed-phase and half-step policies, explicit nesting and immediate-parent reuse metadata.
- Add nested composite Simpson reference levels, ordered fallible batches, optional bounded output caching and complete-increment evaluation budgets.
- Provide last-complete-estimate evidence on bounded stops and failures. Optional tolerance stopping uses declared empirical indicators, not guaranteed bounds.
- Correct contour error estimation to use the full pullback, consistently apply the chosen Mean/Max norm and remove an implicit unit floor from relative scaling.
- Reuse integration-local scratch and output accumulation storage, and avoid unused buffers/sample-disabled finalisation work.
- Detect bounded catastrophic sample loss during refinement. Wholly unsampled and partially missed features remain possible; inspect convergence and use appropriate breakpoints/references.
- Declare and test Rust 1.87 as the minimum supported compiler.

The existing adaptive integration entrypoints remain available. Numerical error/termination behaviour can change because of corrected metrics and explicit unresolved-refinement failures. Generated Gauss–Kronrod order eligibility is unchanged; the new public prepared rule exposes only the qualified default coefficients. No new parallel runtime, global cache or automatic error guarantee is introduced.
