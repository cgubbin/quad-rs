# Complete periodic integration requirements

## Why

quad-rs0.6.0 delivered the approved bounded rule/evaluation tranche, but did not satisfy all of issue16's original interface and diagnostic requirements. Do not declare the issue complete from that narrower scope. Target one additive0.7.0 release after qualification.

## What changes

Provide reusable circle/ellipse maps, generic periodic-map integration through the existing complex entrypoints, explicitly configured initial/maximum counts and phase, successive-level history and empirical geometric-rate diagnostics. Preserve default Gauss–Kronrod dispatch and mathematical limitations. Audit issues15–17 against original requests rather than marking narrower specifications as full issue coverage.

## Acceptance

Public rule/entrypoint equivalence; unchanged default results and sampling; fallible callbacks, source/map failures and count/budget boundaries; analytic circle convergence at multiple pole distances; independently checked ellipse nodes/weights and reversal; empirical rate discrimination above roundoff; rate evidence becomes unavailable when unresolved, aliased or roundoff-dominated. Half-step phase/reuse remains explicit. Rectangular contours are not silently treated as smooth periodic maps.

All existing stable/MSRV1.87/fmt/clippy/coverage/package/registry-consumer gates apply. No publication before complete requirement audit and green exact-head/main qualification.
