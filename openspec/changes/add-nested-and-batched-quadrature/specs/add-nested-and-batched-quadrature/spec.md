## ADDED Requirements

### Requirement: Add nested and batched quadrature
The implementation SHALL preserve the mathematical and numerical contracts of the supported continuous rule inputs.

#### Scenario: Independent consumer qualification
- GIVEN the declared map, rule and numerical support
- WHEN the public consumer applies the rule
- THEN independent numerical validation satisfies these criteria: Exact nested point counts; bit-identical serial and ordered batches across completion orders; wrong-length/nonfinite/user-error controls; strict no-budget-overshoot tests; independent smooth, endpoint, oscillatory and narrow-feature references; separate runtime/memory/cache costs.
