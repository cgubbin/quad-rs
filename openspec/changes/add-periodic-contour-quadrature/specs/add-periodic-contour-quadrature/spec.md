## ADDED Requirements

### Requirement: Add periodic contour quadrature
The implementation SHALL preserve the mathematical and numerical contracts of the supported continuous rule inputs.

#### Scenario: Independent consumer qualification
- GIVEN the declared map, rule and numerical support
- WHEN the public consumer applies the rule
- THEN independent numerical validation satisfies these criteria: Circle Cauchy integral absolute error below 1e-12 at radius ratio 0.2 by N=32; slower measured convergence near the contour; ellipse primitive and reversed-orientation checks; exact nesting/evaluation counts; explicit half-step non-reuse; polynomial aliasing controls; no changed default-driver results.
