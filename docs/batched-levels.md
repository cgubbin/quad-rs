# Nested rules, ordered batches and evaluation budgets

`SimpsonRule` is a composite Simpson reference rule on a continuous map, with both endpoints included. The interval count is a power of two, at least two. Doubling retains the old points exactly. Physical weights contain the map derivative once; old weights generally change nonuniformly. On levels with at least four intervals, embedded weights reconstruct the preceding Simpson rule. The initial two-interval level has no embedded Simpson rule.

`evaluate_levels` is an opt-in bounded path for `RefinementRule::Simpson` or `Periodic`. Existing `integrate_*` entrypoints and defaults are unchanged. A callback receives ordered new points and returns the corresponding outputs in that order:

```rust
|points: &[f64]| -> Result<Vec<f64>, MyError> { /* caller evaluation */ }
```

The callback may run work in parallel but must restore request order. Summation always follows full-level node order, independent of batch size, scheduling or cache policy, given identical pointwise outputs. The library adds no parallel runtime. Scalar, complex and existing `IntegrationOutput` arrays are supported; shapes must be compatible under the existing output contract.

## Reuse and memory

`EvaluationCache::None` retains no sample outputs between levels. `Values { max_values }` opts into integration-local reuse for a deterministic, unchanged map and callback. Old values are moved into current-level slots, rather than cloned. There is no floating-coordinate or process-global cache. Fixed-phase periodic and Simpson refinement reuse old samples; half-step periodic levels do not.

The cache limit bounds the number of outputs in a complete level, not total bytes or peak process memory. Previous/current slot arrays and one callback chunk coexist during refinement. Batch storage is bounded by `batch_size` (capped to the node count); the rule streams metadata. Large outputs can make caching costly, so it is optional. Periodic aggregate-only updates and more elaborate caller-owned caches are not implemented here.

## Budgets and stopping

`EvaluationLimits` sets maximum point requests, maximum complete levels, batch size, cache policy, error norm and an optional `EvaluationTolerance`. Before evaluating a level, the driver checks whether the complete new increment fits the remaining budget. If not, it returns the preceding complete estimate, or `None` if no level fits. It never inserts zero for missing values or overshoots the request budget. Callback failures count all requested points in that batch, even if the callback fails before computing them all.

`EvaluationReport` preserves the last complete estimate, raw level difference, error indicator, requested evaluation count, completed levels, last-level node count and explicit stop reason. Callback, cardinality, nonfinite data, invalid limits and mapping failures return `EvaluationFailure` with that same complete evidence. A partial-level sum is never exposed as an achieved estimate.

Tolerance stopping is optional. It compares the error indicator to `max(absolute, relative * norm(estimate))` for the requested consecutive checks. For Simpson the indicator is the coarse/fine difference divided by 15; for periodic trapezoid it is the raw difference. These are smoothness-dependent indicators, not error bounds. `ToleranceIndicator` names the evidence obtained; it does not certify physical completeness or exclude aliasing and missed features. Simpson minus trapezoid is not generally the higher-order Simpson error.

A bounded catastrophic sample-collapse guard rejects a refinement whose weighted sample magnitudes disappear to roundoff relative to the preceding estimate. This is deliberately limited: a feature that was never sampled can still be missed. Tests preserve both this failure control and an unsampled-feature negative control.

## Choosing a rule

The independent Simpson/Clenshaw–Curtis comparison covers smooth, endpoint, oscillatory and narrow-feature analytic references at matched node counts. Performance depends on regularity and feature location. This release adds the simple nested Simpson reference; it does not assert universal dominance over local adaptive Simpson, nor implement Clenshaw–Curtis or Gauss–Patterson. Generated tables, nonuniform old-weight updates and further rule selection need their own qualification.

Run `cargo run --example bounded_levels` for batching, caching and a budget that retains four complete levels. For expensive callbacks, reuse saves evaluations; for cheap callbacks, allocation and bookkeeping may dominate. Increase batch size to amortise callback/output-vector overhead, subject to memory requirements.
