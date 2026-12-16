## ADDED Requirements

### Requirement: Expose reusable quadrature rules
The implementation SHALL preserve the mathematical and numerical contracts of the supported continuous rule inputs.

#### Scenario: Independent consumer qualification
- GIVEN the declared map, rule and numerical support
- WHEN the public consumer applies the rule
- THEN independent numerical validation satisfies these criteria: Polynomial moments through degree 19 within 2e-13 absolute error for normalised f64 default-rule fixtures; line/arc orientation and scale checks; unchanged extraction-only driver value/error/callback/sample fingerprints; no additional per-panel allocation; public consumer example; all-feature, feature-disabled and Rust 1.87 CI.
