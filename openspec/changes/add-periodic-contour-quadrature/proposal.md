# Add periodic contour quadrature

## Why

Address quad-rs #16 with continuous, caller-independent quadrature capabilities.

## What changes

Add explicit periodic trapezoidal levels for circles, ellipses and caller-declared smooth periodic maps through the rule API. Support N→2N refinement, phase policy, limits and numerical evidence. Keep the current default driver unchanged; introduce any adaptive periodic convenience path separately.

## Dependencies

Depends on #15. Fixed-level construction precedes adaptive convenience integration.

## Acceptance

Circle Cauchy integral absolute error below 1e-12 at radius ratio 0.2 by N=32; slower measured convergence near the contour; ellipse primitive and reversed-orientation checks; exact nesting/evaluation counts; explicit half-step non-reuse; polynomial aliasing controls; no changed default-driver results.

No automatic merge or publication. Use a coordinated release after qualification.
