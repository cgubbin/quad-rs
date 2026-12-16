# Changelog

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
