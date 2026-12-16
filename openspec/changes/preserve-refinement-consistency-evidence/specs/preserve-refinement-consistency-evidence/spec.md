## ADDED Requirements

### Requirement: Report catastrophic loss explicitly
Refinement SHALL reject child response collapse at the declared rounding scale instead of accepting it as convergence.

#### Scenario: Previously sampled narrow peak disappears
- GIVEN the validated compact peak sampled by the parent but missed by its first children
- WHEN refinement is attempted
- THEN integration returns UnresolvedRefinement for the affected piece.

#### Scenario: Nonzero children cancel
- GIVEN resolved opposite child contributions
- WHEN their sum is near zero but their individual magnitudes remain resolved
- THEN cancellation alone does not trigger the collapse diagnostic.

### Requirement: Do not fabricate a missing contribution
The guard SHALL reject unresolved evidence rather than inventing an integral correction or a certified error bound.

#### Scenario: Caller supplies known support boundaries
- GIVEN physical breakpoints resolving the supported compact peak
- WHEN integration is retried
- THEN its analytic integral is recovered within the requested tolerance.
