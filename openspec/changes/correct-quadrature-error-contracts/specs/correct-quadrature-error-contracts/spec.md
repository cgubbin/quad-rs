## ADDED Requirements

### Requirement: Scale relative tolerance consistently
The integration state SHALL use the configured reduction of the global integral as the relative scale, without a unit denominator floor.

#### Scenario: Small-amplitude oscillatory integral
- GIVEN relative-only tolerance and an amplitude scaled from 1 to 1e-12
- WHEN the supported analytic oscillatory fixture converges
- THEN its actual relative error meets the requested tolerance at each amplitude.

### Requirement: Use a consistent local variation and output metric
Local error control SHALL reduce the pulled-back integrand, its variation and the roundoff scale with the selected Mean/Max metric.

#### Scenario: Coordinate and component replication
- GIVEN supported straight-interval rescaling and repeated identical array components
- WHEN the same attainable normwise tolerance is requested
- THEN the error contract remains consistent with the analytic integral.

### Requirement: Preserve physical contour samples
Stored values SHALL remain physical source values and weights SHALL include the contour derivative exactly once.

#### Scenario: Complex contour reconstruction
- GIVEN retained samples on a supported contour
- WHEN the caller sums value times weight
- THEN the result agrees with the quadrature estimate.
