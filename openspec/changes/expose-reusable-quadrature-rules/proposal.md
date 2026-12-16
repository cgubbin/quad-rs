# Expose reusable quadrature rules

## Why

Address quad-rs #15 with continuous, caller-independent quadrature capabilities.

## What changes

Expose physical nodes, weights and explicit reuse metadata independently of adaptive stopping. Share canonical mapping with the current Gauss–Kronrod driver, preserving its arithmetic and physical samples. Start with the validated default 10/21 coefficients. Keep generated-order eligibility explicit rather than assuming arbitrary rules are qualified.

## Dependencies

First package. Issues #16 and #17 depend on its map, node identity and weight contracts.

## Acceptance

Polynomial moments through degree 19 within 2e-13 absolute error for normalised f64 default-rule fixtures; line/arc orientation and scale checks; unchanged extraction-only driver value/error/callback/sample fingerprints; no additional per-panel allocation; public consumer example; all-feature, feature-disabled and Rust 1.87 CI.

No automatic merge or publication. Use a coordinated release after qualification.
