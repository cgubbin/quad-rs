# Add nested and batched quadrature

## Why

Address quad-rs #17 with continuous, caller-independent quadrature capabilities.

## What changes

Implement one independently validated nested reference rule, per-integration opt-in caching, ordered fallible batches and an opt-in budget report retaining complete achieved estimates. Compare Simpson and Clenshaw–Curtis before selecting additional rules. Defer Gauss–Patterson until its construction or table provenance is qualified.

## Dependencies

Depends on #15 and reuses #16 metadata where applicable. Rule, cache/batch and budget subtranches remain independently reviewable.

## Acceptance

Exact nested point counts; bit-identical serial and ordered batches across completion orders; wrong-length/nonfinite/user-error controls; strict no-budget-overshoot tests; independent smooth, endpoint, oscillatory and narrow-feature references; separate runtime/memory/cache costs.

No automatic merge or publication. Use a coordinated release after qualification.
