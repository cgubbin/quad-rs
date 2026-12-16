# Design

For z(t), t∈[0,1), use t_j=j/N+δ modulo one and physical weight z′(t_j)/N; do not duplicate the endpoint. Fixed physical phase δ permits exact nesting: old j maps to new 2j. A half-step relative to every new grid uses δ_N=1/(2N) and generally reuses none of the preceding grid. Expose distinct phase policies and non-reuse metadata rather than silently conflating these requirements.

Circles/ellipses are smooth by construction. A generic periodic map has an explicit caller contract; matching endpoints alone does not establish smoothness or analyticity. Rectangular quadtree contours do not qualify for exponential-periodic claims. Offsetting nodes does not regularise a pole on the integration path.

Successive-level differences and fitted geometric rates are empirical indicators, not rigorous bounds without analytic-domain and magnitude information. Retain high-frequency aliasing negative controls and assess independent-phase diagnostics before claiming adaptive convergence. Begin with fixed levels before convenience stopping logic.

## Bounded implementation

`PeriodicTrapezoidRule<F>` accepts a power-of-two count and `PeriodicPhase::{Fixed,HalfStep}`. It streams existing `QuadratureNode` metadata without allocations or integrand storage. `refined()` doubles the count; `reused_index` is explicit evidence about the immediate parent only, with unchanged map/integrand context. IDs remain level-local. No convergence policy, extrapolated estimate, fitting, automatic cache or adaptive integration entrypoint is introduced.

Counts exceeding `1/(4 epsilon)` are rejected conservatively to preserve parameter spacing, as are invalid phases, overflow and nonfinite mappings. Smooth periodicity is a caller contract, not inferred from the map. Cauchy, ellipse, orientation, exact-reuse, f32, nonfinite and polynomial-aliasing controls qualify the fixed-level slice. A full `ContourMap` implements geometry; no extra periodic marker trait is required merely to assert unverified smoothness.
